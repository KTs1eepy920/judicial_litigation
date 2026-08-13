"""供评测脚本共用的小型工具。

这里保留的是读取样例、接口预检和安全摘要等通用能力。正常评测的输出格式在
``run_evaluation.py`` 中单独定义；A/B 评测仍可继续使用它原有的报告格式。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field

from judicial_litigation.llm import API_KEY_ENV, DEFAULT_API_BASE_URL, TokenUsageSnapshot
from judicial_litigation.models import ChineseModel, ImportanceValue, NewsInput


class GoldAnswer(ChineseModel):
    """当前小样本中用于对照的人工答案。"""

    cases: list[object] = Field(default_factory=list, alias="案件事实")
    importance_level: ImportanceValue = Field(alias="重要性等级")


class GoldSample(NewsInput):
    """一条正式输入，外加评测编号和人工等级。"""

    sample_id: str = Field(alias="id", min_length=1)
    gold_answer: GoldAnswer = Field(alias="人工标准答案")


def _load_jsonl(path: Path) -> list[GoldSample]:
    """读取明确指定的 JSONL，并把格式错误定位到具体行。"""

    samples: list[GoldSample] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            sample = GoldSample.model_validate_json(line)
        except Exception as exc:
            raise ValueError(f"{path.name}第{line_number}行格式错误：{exc}") from exc
        if sample.sample_id in seen_ids:
            raise ValueError(f"{path.name}存在重复id：{sample.sample_id}")
        seen_ids.add(sample.sample_id)
        samples.append(sample)
    if not samples:
        raise ValueError(f"{path}中没有样例")
    return samples


def _prepare_output_dir(output_dir: Path) -> tuple[Path, Path]:
    """A/B 评测专用：保留它原有的 report.json 和 traces/ 输出合同。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"
    traces_dir = output_dir / "traces"
    if report_path.exists() or (traces_dir.exists() and any(traces_dir.iterdir())):
        raise FileExistsError(f"{output_dir}已有评测结果，请换一个新的输出目录名")
    traces_dir.mkdir(parents=True, exist_ok=True)
    return report_path, traces_dir


def _safe_file_stem(sample_id: str) -> str:
    """把案例编号限制为安全文件名，避免被解释成目录路径。"""

    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", sample_id).strip("._")
    return stem or "sample"


def _safe_api_base_url(url: str) -> str:
    """报告只保留接口地址主体，不保存可能含密钥的查询参数。"""

    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _safe_exception_text(exc: Exception) -> str:
    """记录异常类型和简短原因，同时移除当前环境中的 API Key。"""

    text = f"{type(exc).__name__}: {exc}"
    api_key = os.getenv(API_KEY_ENV, "").strip()
    if api_key:
        text = text.replace(api_key, "<API_KEY已隐藏>")
    return text[:500]


def _write_json(path: Path, payload: object) -> None:
    """一次性写入格式化 JSON。"""

    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _short_text(value: object, limit: int = 100) -> str:
    text = "" if value is None else str(value)
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[: limit - 1] + "…"


def _usage_snapshot(pipeline: object) -> TokenUsageSnapshot | None:
    """从流水线或其后端读取不含正文的 Token 累计快照。"""

    for candidate in (pipeline, getattr(pipeline, "backend", None)):
        snapshot_method = getattr(candidate, "usage_snapshot", None)
        if callable(snapshot_method):
            snapshot = snapshot_method()
            if isinstance(snapshot, TokenUsageSnapshot):
                return snapshot
    return None


def _usage_delta(
    before: TokenUsageSnapshot | None,
    after: TokenUsageSnapshot | None,
) -> dict[str, object]:
    """计算一段执行产生的 Token，并说明第三方 usage 是否完整返回。"""

    if before is None or after is None:
        return {
            "请求次数": None,
            "返回Usage的请求数": None,
            "输入Token数": None,
            "输出Token数": None,
            "总Token数": None,
            "统计状态": "后端不支持",
        }

    delta = after.delta_from(before)
    if delta.request_count == 0:
        status = "无模型调用"
    elif delta.reported_request_count == delta.request_count:
        status = "完整"
    elif delta.reported_request_count == 0:
        status = "未返回"
    else:
        status = "部分"
    return {
        "请求次数": delta.request_count,
        "返回Usage的请求数": delta.reported_request_count,
        "输入Token数": delta.prompt_tokens,
        "输出Token数": delta.completion_tokens,
        "总Token数": delta.total_tokens,
        "统计状态": status,
    }


def _request_log_snapshot(pipeline: object) -> list[dict[str, object]]:
    """读取后端安全请求日志；不支持时返回空列表。"""

    for candidate in (pipeline, getattr(pipeline, "backend", None)):
        snapshot_method = getattr(candidate, "request_log_snapshot", None)
        if callable(snapshot_method):
            snapshot = snapshot_method()
            if isinstance(snapshot, (list, tuple)):
                return [dict(item) for item in snapshot if isinstance(item, dict)]
    return []


def _request_log_delta(
    before: list[dict[str, object]],
    after: list[dict[str, object]],
) -> list[dict[str, object]]:
    """切出当前操作新产生的安全请求日志。"""

    if len(after) >= len(before) and after[: len(before)] == before:
        return after[len(before) :]
    return after


def _find_preflight_target(pipeline: object):
    """从流水线或其后端取得可选的预检方法。"""

    for candidate in (pipeline, getattr(pipeline, "backend", None)):
        method = getattr(candidate, "preflight", None)
        if callable(method):
            return method
    return None


def _run_preflight(
    pipeline: object,
    model: str,
    api_base_url: str,
) -> dict[str, object]:
    """A/B 评测沿用的安全接口预检。"""

    preflight_target = _find_preflight_target(pipeline)
    usage_before = _usage_snapshot(pipeline)
    logs_before = _request_log_snapshot(pipeline)
    started = perf_counter()
    if preflight_target is None:
        return {
            "状态": "未执行",
            "模型": model,
            "API地址": _safe_api_base_url(api_base_url),
            "耗时秒数": 0.0,
            "Token用量": _usage_delta(usage_before, _usage_snapshot(pipeline)),
            "安全请求日志": [],
            "错误": "当前为离线或自定义后端，未发起真实接口预检",
        }
    try:
        preflight_target()
    except Exception as exc:
        return {
            "状态": "失败",
            "模型": model,
            "API地址": _safe_api_base_url(api_base_url),
            "耗时秒数": round(perf_counter() - started, 3),
            "Token用量": _usage_delta(usage_before, _usage_snapshot(pipeline)),
            "安全请求日志": _request_log_delta(
                logs_before, _request_log_snapshot(pipeline)
            ),
            "错误": _safe_exception_text(exc),
        }
    return {
        "状态": "通过",
        "模型": model,
        "API地址": _safe_api_base_url(api_base_url),
        "耗时秒数": round(perf_counter() - started, 3),
        "Token用量": _usage_delta(usage_before, _usage_snapshot(pipeline)),
        "安全请求日志": _request_log_delta(logs_before, _request_log_snapshot(pipeline)),
        "错误": None,
    }


def _print_preflight_progress(preflight: dict[str, object]) -> None:
    """A/B 评测终端只显示预检结论。"""

    status = preflight["状态"]
    if status == "通过":
        print(f"接口预检：通过；耗时 {preflight['耗时秒数']} 秒；详细信息将写入 report.json")
    elif status == "未执行":
        print("接口预检：未执行（当前使用离线或自定义后端）")
    else:
        print("接口预检：失败；已停止案例评测，详见 report.json 的安全请求日志")


def _flow_status(predicted: ImportanceValue, technical_error: str | None) -> str:
    if technical_error:
        return "技术失败"
    if predicted == ImportanceValue.NEEDS_REVIEW:
        return "需人工确认"
    return "已完成"
