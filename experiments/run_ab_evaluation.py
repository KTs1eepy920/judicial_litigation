"""比较当前分步流水线与一次直接 Prompt 的小样本 A/B 评测。

A 固定为项目现有的“术语 → 证据 → 谓词 → 金额 → Z3”链路；B 只发起一次
模型调用，直接给出最终四字段。两边都使用同一份新闻、人工等级、模型和接口。
对外结果始终只有“事件标签、重要性等级、舆情摘要、判断理由”四个字段；性能、
证据检查和技术错误只写入评测报告及调试日志。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from pydantic import Field

from judicial_litigation.evidence import ArticleText
from experiments.evaluation_support import (
    GoldSample,
    _find_preflight_target,
    _flow_status,
    _load_jsonl,
    _prepare_output_dir,
    _print_preflight_progress,
    _request_log_delta,
    _request_log_snapshot,
    _run_preflight,
    _safe_api_base_url,
    _safe_exception_text,
    _safe_file_stem,
    _short_text,
    _usage_delta,
    _usage_snapshot,
    _write_json,
)
from judicial_litigation.llm import (
    DEFAULT_API_BASE_URL,
    DEFAULT_MODEL,
    LLMProcessingError,
    LLMTokenBackend,
)
from judicial_litigation.models import (
    ChineseModel,
    EvidenceMatchMode,
    EvidenceSource,
    FinalOutput,
    ImportanceValue,
    NewsInput,
)
from judicial_litigation.pipeline import JudicialLitigationPipeline


DIRECT_PROMPT_VERSION = "direct-v0"

# B 的业务边界与 A 的公开规则一致，但不接收 A 的术语、谓词或调试轨迹。
DIRECT_SYSTEM_PROMPT = """
你是司法诉讼舆情重要性判定器。你必须在一次回答中直接完成判断，不会收到任何
其他模型的术语、谓词或中间结果。只能依据输入给出的标题、正文、主体及主体属性，
不得使用外部知识或猜测。

判定规则：
1. 事件标签不是“司法诉讼”时，重要性等级为“无对应事件规则”。
2. 只判断输入“主体”本人，不把子公司、母公司、关联公司或简称不明的主体算给它。
3. 每个独立案件分别判断，案件之间的金额、角色和事实绝不合并。
4. 主体作为被告、被申请人、被执行人或原审被告等被动方时，等级为“3”。
5. 主体作为原告、申请人、申请执行人或原审原告等主动方时：金融机构的主体本人
   明确诉请总额不少于5000万元、国有企业背景产业公司的主体本人明确诉请总额不少于
   1000万元、民营企业背景产业公司的主体本人明确诉请总额不少于300万元，分别为
   等级“3”。
6. 只有正文明确写出“输入主体本人”的诉请总额、涉案金额或诉讼标的总额才可比较门槛。
   不得把本金、利息、违约金等分项相加；不得把判决金额、对方金额、注册资本或其他
   案件金额当作主体本人诉请总额。
7. 所需角色、主体属性和金额事实都明确且没有命中等级3规则时，等级为“2”。
8. 角色、主体归属、金额归属或门槛事实缺失、冲突或无法唯一判断时，等级为“需人工确认”。
   一篇文章只要任一独立案件已明确命中等级3，整篇就是等级3。

写作要求：
- “舆情摘要”只简要复述原文已明确的事实，不得编造。
- “判断理由”说明实际角色、命中的规则或人工确认原因，不得编造未出现的金额或身份。
- “原文证据”仅用于评测日志；决定等级的 quote 必须来自正文。等级2或3至少提供一条
  证据；“需人工确认”可为空。
""".strip()


class DirectEvidence(ChineseModel):
    """直接 Prompt 为自身判断返回的一条可逐字检查的原文证据。"""

    quote: str = Field(alias="原文")
    source: EvidenceSource = Field(alias="来源")
    explanation: str = Field(alias="用途")


class DirectPromptResponse(ChineseModel):
    """B 的内部结构化返回；公开给业务方时只取其中的最终四字段。"""

    final_output: FinalOutput = Field(alias="最终判定")
    evidence: list[DirectEvidence] = Field(default_factory=list, alias="原文证据")


def build_direct_user_prompt(news: NewsInput) -> str:
    """只把当前案例的原始输入交给 B，杜绝从 A 泄漏任何中间信息。"""

    return "请根据以下一条输入直接完成重要性判定。\n\n" + json.dumps(
        news.model_dump(by_alias=True, mode="json"),
        ensure_ascii=False,
        indent=2,
    )


class DirectPromptRunner:
    """B 方案的单次模型调用器；一条新闻恰好调用一次结构化接口。"""

    def __init__(
        self,
        backend: LLMTokenBackend | None = None,
        *,
        model: str = DEFAULT_MODEL,
        api_base_url: str = DEFAULT_API_BASE_URL,
    ) -> None:
        self.backend = backend or LLMTokenBackend(
            model=model,
            api_base_url=api_base_url,
        )

    def usage_snapshot(self):
        """转交 Token 快照，使 A/B 评测能以相同方式记录 B 的成本。"""

        return self.backend.usage_snapshot()

    def request_log_snapshot(self):
        """转交安全请求日志；日志不包含新闻正文、提示词或密钥。"""

        return self.backend.request_log_snapshot()

    def run(self, news: NewsInput) -> DirectPromptResponse:
        """对一条新闻执行唯一一次直接 Prompt 调用。"""

        return self.backend.request_structured(
            system_prompt=DIRECT_SYSTEM_PROMPT,
            user_prompt=build_direct_user_prompt(news),
            response_model=DirectPromptResponse,
            stage="直接Prompt判定",
        )


@dataclass
class MethodOutcome:
    """评测器内部使用的单方案结果，不改变两边对外的四字段输出合同。"""

    final_output: dict[str, object]
    predicted: ImportanceValue
    elapsed_seconds: float
    technical_error: str | None
    evidence_issues: list[str]
    usage: dict[str, object]
    request_logs: list[dict[str, object]]
    trace: dict[str, object]


def evaluate_ab_file(
    dataset_path: Path,
    output_dir: Path,
    model: str,
    api_base_url: str = DEFAULT_API_BASE_URL,
    *,
    pipeline: object | None = None,
    direct_runner: object | None = None,
    show_progress: bool = True,
) -> dict[str, object]:
    """用同一数据集依次运行 A 与 B，并生成可直接比较的报告。"""

    samples = _load_jsonl(dataset_path)
    report_path, traces_dir = _prepare_output_dir(output_dir)
    active_pipeline = pipeline or JudicialLitigationPipeline(
        backend=LLMTokenBackend(model=model, api_base_url=api_base_url)
    )
    active_direct_runner = direct_runner or DirectPromptRunner(
        model=model,
        api_base_url=api_base_url,
    )

    started_at = datetime.now(timezone.utc)
    run_started = perf_counter()
    preflight = _run_preflight(active_pipeline, model, api_base_url)
    if show_progress:
        _print_preflight_progress(preflight)
    if preflight["状态"] == "失败":
        report = _stopped_report(
            dataset_path,
            model,
            api_base_url,
            started_at,
            preflight,
        )
        _write_json(report_path, report)
        return report

    rows: list[dict[str, object]] = []
    for index, sample in enumerate(samples, 1):
        news = _news_from_sample(sample)
        project = _evaluate_project_method(active_pipeline, news)
        direct = _evaluate_direct_method(active_direct_runner, news)
        expected = sample.gold_answer.importance_level
        row = _comparison_row(sample.sample_id, expected, project, direct)
        rows.append(row)
        _write_method_traces(traces_dir, sample.sample_id, project, direct)
        if show_progress:
            print(f"[{index}/{len(samples)}] 案例 {sample.sample_id} 的 A/B 对比已完成")

    finished_at = datetime.now(timezone.utc)
    report: dict[str, object] = {
        "本次运行": {
            "数据集": str(dataset_path.resolve()),
            "模型": model,
            "API地址": _safe_api_base_url(api_base_url),
            "开始时间_UTC": started_at.isoformat(),
            "结束时间_UTC": finished_at.isoformat(),
        },
        "试验设置": {
            "A方案": "当前项目：术语→证据→谓词→金额→Z3",
            "B方案": "一次直接Prompt：原始输入→最终四字段",
            "B提示词版本": DIRECT_PROMPT_VERSION,
            "B提示词SHA256": hashlib.sha256(
                DIRECT_SYSTEM_PROMPT.encode("utf-8")
            ).hexdigest(),
            "最终输出字段": ["事件标签", "重要性等级", "舆情摘要", "判断理由"],
            "说明": "B 不接收 A 的术语、谓词、证据或调试轨迹。",
        },
        "接口预检": preflight,
        "汇总对比": {
            "当前项目": _build_method_summary(rows, "当前项目评测"),
            "直接Prompt": _build_method_summary(rows, "直接Prompt评测"),
            "预检消耗Token数": _known_total_tokens(preflight.get("Token用量")),
            "端到端总耗时秒数": round(perf_counter() - run_started, 3),
        },
        "案例对比": rows,
    }
    _write_json(report_path, report)
    return report


def _news_from_sample(sample: GoldSample) -> NewsInput:
    """去掉只属于评测的 id 和人工答案，恢复两边完全相同的正式输入。"""

    return NewsInput.model_validate(
        sample.model_dump(
            by_alias=True,
            mode="json",
            exclude={"sample_id", "gold_answer"},
        )
    )


def _evaluate_project_method(pipeline: object, news: NewsInput) -> MethodOutcome:
    """执行 A，并把已有流水线的内部轨迹只写入 A 的日志。"""

    usage_before = _usage_snapshot(pipeline)
    logs_before = _request_log_snapshot(pipeline)
    started = perf_counter()
    try:
        result = pipeline.run(news)  # type: ignore[attr-defined]
        final = result.final
        predicted = final.importance_level
        technical_error = result.trace.technical_error
        evidence_issues = list(result.trace.evidence_issues)
        trace = result.trace.model_dump(mode="json")
    except Exception as exc:
        technical_error = _safe_exception_text(exc)
        evidence_issues = []
        predicted = ImportanceValue.NEEDS_REVIEW
        final = _technical_failure_output(news, technical_error)
        trace = {"technical_error": technical_error}
    return MethodOutcome(
        final_output=final.model_dump(by_alias=True, mode="json"),
        predicted=predicted,
        elapsed_seconds=round(perf_counter() - started, 3),
        technical_error=technical_error,
        evidence_issues=evidence_issues,
        usage=_usage_delta(usage_before, _usage_snapshot(pipeline)),
        request_logs=_request_log_delta(logs_before, _request_log_snapshot(pipeline)),
        trace=trace,
    )


def _evaluate_direct_method(runner: object, news: NewsInput) -> MethodOutcome:
    """执行 B；证据只做外部检查，绝不因此篡改 B 已给出的等级。"""

    usage_before = _usage_snapshot(runner)
    logs_before = _request_log_snapshot(runner)
    started = perf_counter()
    try:
        response = runner.run(news)  # type: ignore[attr-defined]
        if not isinstance(response, DirectPromptResponse):
            raise TypeError("直接Prompt运行器必须返回 DirectPromptResponse")
        final = response.final_output
        predicted = final.importance_level
        technical_error = None
        evidence_issues = _direct_evidence_issues(news, response)
        trace = response.model_dump(by_alias=True, mode="json")
    except Exception as exc:
        technical_error = _safe_exception_text(exc)
        evidence_issues = []
        predicted = ImportanceValue.NEEDS_REVIEW
        final = _technical_failure_output(news, technical_error)
        trace = {"technical_error": technical_error}
    return MethodOutcome(
        final_output=final.model_dump(by_alias=True, mode="json"),
        predicted=predicted,
        elapsed_seconds=round(perf_counter() - started, 3),
        technical_error=technical_error,
        evidence_issues=evidence_issues,
        usage=_usage_delta(usage_before, _usage_snapshot(runner)),
        request_logs=_request_log_delta(logs_before, _request_log_snapshot(runner)),
        trace=trace,
    )


def _technical_failure_output(news: NewsInput, error: str) -> FinalOutput:
    """两种方案发生技术故障时，都用相同四字段合同表达未完成状态。"""

    return FinalOutput(
        事件标签=news.event_label,
        重要性等级=ImportanceValue.NEEDS_REVIEW,
        舆情摘要=_short_text(news.title or news.body, 200),
        判断理由=f"技术处理失败（{error}），未形成业务等级，需人工确认。",
    )


def _direct_evidence_issues(
    news: NewsInput,
    response: DirectPromptResponse,
) -> list[str]:
    """按与项目方案相同的规则检查 B 的正文引用，不改写 B 的等级。"""

    issues: list[str] = []
    article = ArticleText(title=news.title, body=news.body)
    if response.final_output.importance_level in {
        ImportanceValue.LEVEL_2,
        ImportanceValue.LEVEL_3,
    } and not response.evidence:
        issues.append("直接Prompt未提供原文证据")
    for index, item in enumerate(response.evidence, 1):
        mode = article.match(item.quote, item.source, require_body=True)
        if mode == EvidenceMatchMode.NON_BODY:
            issues.append(f"第{index}条决定性证据来自标题，不可用于等级判断")
        elif mode == EvidenceMatchMode.MISSING:
            issues.append(f"第{index}条证据不能在正文按原样或格式标准化后找到")
    return issues


def _comparison_row(
    sample_id: str,
    expected: ImportanceValue,
    project: MethodOutcome,
    direct: MethodOutcome,
) -> dict[str, object]:
    """同一案例只并排呈现两份相同合同的最终输出，其他信息归入评测字段。"""

    return {
        "id": sample_id,
        "人工结果": expected.value,
        "当前项目输出": project.final_output,
        "直接Prompt输出": direct.final_output,
        "当前项目评测": _method_evaluation(expected, project),
        "直接Prompt评测": _method_evaluation(expected, direct),
    }


def _method_evaluation(
    expected: ImportanceValue,
    outcome: MethodOutcome,
) -> dict[str, object]:
    """把不属于最终业务输出的评测信息与四字段结果明确隔离。"""

    return {
        "是否严格正确": outcome.predicted == expected,
        "流程状态": _flow_status(outcome.predicted, outcome.technical_error),
        "技术错误": outcome.technical_error,
        "证据检查状态": "有问题"
        if outcome.evidence_issues
        else "未完成"
        if outcome.technical_error
        else "通过",
        "证据问题明细": outcome.evidence_issues,
        "单条耗时秒数": outcome.elapsed_seconds,
        "Token用量": outcome.usage,
        "模型请求安全日志": outcome.request_logs,
    }


def _write_method_traces(
    traces_dir: Path,
    sample_id: str,
    project: MethodOutcome,
    direct: MethodOutcome,
) -> None:
    """为两种方法分开保存内部轨迹，避免把 A 的中间结果交给 B。"""

    stem = _safe_file_stem(sample_id)
    _write_json(
        traces_dir / f"{stem}_current_project.json",
        {
            "方案": "当前项目",
            "内部轨迹": project.trace,
            "最终四字段": project.final_output,
            "证据问题明细": project.evidence_issues,
            "性能": {"单条耗时秒数": project.elapsed_seconds, "Token用量": project.usage},
            "模型请求安全日志": project.request_logs,
            "技术错误": project.technical_error,
        },
    )
    _write_json(
        traces_dir / f"{stem}_direct_prompt.json",
        {
            "方案": "一次直接Prompt",
            "内部轨迹": direct.trace,
            "最终四字段": direct.final_output,
            "证据问题明细": direct.evidence_issues,
            "性能": {"单条耗时秒数": direct.elapsed_seconds, "Token用量": direct.usage},
            "模型请求安全日志": direct.request_logs,
            "技术错误": direct.technical_error,
        },
    )


def _build_method_summary(
    rows: list[dict[str, object]],
    evaluation_key: str,
) -> dict[str, object]:
    """按同一套指标汇总 A 或 B；预检成本单列，避免扭曲方案效率。"""

    evaluations = [row[evaluation_key] for row in rows]
    assert all(isinstance(item, dict) for item in evaluations)
    typed = [item for item in evaluations if isinstance(item, dict)]
    count = len(typed)
    outputs_key = "当前项目输出" if evaluation_key == "当前项目评测" else "直接Prompt输出"
    levels = [str(row[outputs_key]["重要性等级"]) for row in rows if isinstance(row[outputs_key], dict)]
    golds = [str(row["人工结果"]) for row in rows]
    level3_false_negatives = sum(gold == "3" and level != "3" for gold, level in zip(golds, levels))
    level3_false_positives = sum(gold != "3" and level == "3" for gold, level in zip(golds, levels))
    token_usages = [item.get("Token用量") for item in typed]
    request_counts = [
        usage.get("请求次数")
        for usage in token_usages
        if isinstance(usage, dict) and isinstance(usage.get("请求次数"), int)
    ]
    total_tokens = [
        usage.get("总Token数")
        for usage in token_usages
        if isinstance(usage, dict) and isinstance(usage.get("总Token数"), int)
    ]
    elapsed = [item.get("单条耗时秒数") for item in typed]
    known_elapsed = [value for value in elapsed if isinstance(value, (int, float))]
    return {
        "案例总数": count,
        "严格正确数": sum(item.get("是否严格正确") is True for item in typed),
        "严格准确率": round(
            sum(item.get("是否严格正确") is True for item in typed) / count,
            4,
        )
        if count
        else None,
        "等级3漏判数": level3_false_negatives,
        "等级3误判数": level3_false_positives,
        "技术失败数": sum(item.get("流程状态") == "技术失败" for item in typed),
        "需人工确认数": sum(item.get("流程状态") == "需人工确认" for item in typed),
        "证据有问题的案例数": sum(item.get("证据检查状态") == "有问题" for item in typed),
        "案例API调用次数": sum(request_counts) if request_counts else None,
        "案例总Token数": sum(total_tokens) if total_tokens else None,
        "案例总耗时秒数": round(sum(known_elapsed), 3) if known_elapsed else None,
        "平均耗时秒数": round(sum(known_elapsed) / count, 3) if count and known_elapsed else None,
    }


def _known_total_tokens(usage: object) -> int | None:
    """仅提取预检中服务端实际返回的 Token；缺失则明确保留为空。"""

    if not isinstance(usage, dict):
        return None
    value = usage.get("总Token数")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _stopped_report(
    dataset_path: Path,
    model: str,
    api_base_url: str,
    started_at: datetime,
    preflight: dict[str, object],
) -> dict[str, object]:
    """接口预检失败时保留安全诊断，但不让任何案例进入 A 或 B。"""

    return {
        "本次运行": {
            "数据集": str(dataset_path.resolve()),
            "模型": model,
            "API地址": _safe_api_base_url(api_base_url),
            "开始时间_UTC": started_at.isoformat(),
            "结束时间_UTC": datetime.now(timezone.utc).isoformat(),
        },
        "试验设置": {
            "A方案": "当前项目：术语→证据→谓词→金额→Z3",
            "B方案": "一次直接Prompt：原始输入→最终四字段",
            "B提示词版本": DIRECT_PROMPT_VERSION,
            "最终输出字段": ["事件标签", "重要性等级", "舆情摘要", "判断理由"],
        },
        "接口预检": preflight,
        "汇总对比": {},
        "案例对比": [],
    }


def _print_summary(report: dict[str, object], output_dir: Path) -> None:
    """终端只显示两边的关键比较数字，单案详情留在 JSON 报告。"""

    comparison = report.get("汇总对比")
    if not isinstance(comparison, dict) or not comparison:
        return
    print("\n本次A/B评测汇总")
    for name in ("当前项目", "直接Prompt"):
        summary = comparison[name]
        assert isinstance(summary, dict)
        accuracy = summary["严格准确率"]
        display_accuracy = "不适用" if accuracy is None else f"{accuracy:.2%}"
        print(
            f"{name}：严格准确率 {display_accuracy}；"
            f"等级3漏判 {summary['等级3漏判数']}；"
            f"案例Token {summary['案例总Token数']}；"
            f"案例耗时 {summary['案例总耗时秒数']} 秒"
        )
    print(f"报告：{output_dir / 'report.json'}")


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数；输出目录必须是一次全新的试验目录。"""

    parser = argparse.ArgumentParser(description="比较当前流水线与一次直接Prompt")
    parser.add_argument("dataset", help="每行一条案例的 JSONL 文件")
    parser.add_argument("--output-dir", required=True, help="全新的 A/B 输出目录")
    parser.add_argument(
        "--model",
        default=os.getenv("LLM_TOKEN_MODEL", DEFAULT_MODEL),
        help=f"模型名称（默认：{DEFAULT_MODEL}）",
    )
    parser.add_argument(
        "--api-base-url",
        default=os.getenv("LLM_TOKEN_API_BASE_URL", DEFAULT_API_BASE_URL),
        help="OpenAI 兼容接口的基础地址",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """运行 A/B 评测并展示紧凑汇总。"""

    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir).expanduser()
    report = evaluate_ab_file(
        Path(args.dataset).expanduser(),
        output_dir,
        args.model,
        args.api_base_url,
    )
    _print_summary(report, output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
