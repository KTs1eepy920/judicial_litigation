"""把每条舆情的实际执行过程写进它自己的 JSON 文件。

本脚本是正常评测入口，不生成汇总报告、HTML 或 traces 文件夹。它不改动
司法判定流水线；只在评测入口旁记录实际输入、模型请求/返回、解析、证据核验、
金额与 Z3 轨迹以及最终返回。
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Callable

from pydantic import BaseModel, ValidationError

from experiments.evaluation_support import (
    GoldSample,
    _load_jsonl,
    _safe_api_base_url,
    _safe_exception_text,
    _safe_file_stem,
    _usage_delta,
    _usage_snapshot,
    _write_json,
)
from judicial_litigation.llm import (
    DEFAULT_API_BASE_URL,
    DEFAULT_MODEL,
    HTTPPost,
    LLMTokenBackend,
    _post_json,
    _unwrap_json_fence,
)
from judicial_litigation.models import (
    ActiveAmountExtractionResult,
    ImportanceValue,
    CaseRoleExtractionResult,
    NewsInput,
    PredicateExtractionResult,
    TermExtractionResult,
)
from judicial_litigation.pipeline import JudicialLitigationPipeline


RECORD_FORMAT = "逐步事实记录-v1"


@dataclass(frozen=True)
class CaseRunSummary:
    """一条案例在终端汇总中需要的少量信息。"""

    sample_id: str
    status: str
    predicted_level: str | None
    gold_level: str
    is_correct: bool | None
    elapsed_seconds: float
    usage: dict[str, object]


class CaseRecordWriter:
    """把一条案例的记录持续写回同一个 JSON 文件。

    写入失败只影响评测记录，绝不改变模型请求、证据核验或 Z3 判定的返回值。
    """

    def __init__(self, path: Path, payload: dict[str, object]) -> None:
        self.path = path
        self.payload = payload
        self.flush()

    def append(self, step: str, **facts: object) -> dict[str, object]:
        records = self.payload["执行记录"]
        assert isinstance(records, list)
        event: dict[str, object] = {
            "序号": len(records) + 1,
            "记录时间_UTC": datetime.now(timezone.utc).isoformat(),
            "步骤": step,
            **facts,
        }
        records.append(event)
        self.flush()
        return event

    def flush(self) -> None:
        _write_json(self.path, self.payload)


class RecordingHTTPPost:
    """透明记录真实 HTTP 调用的请求体、原始响应和异常。

    它把原来的 HTTP 发送函数原样调用，不修改 URL、请求体、响应或异常。鉴权头不
    会写入记录；请求体中没有 API Key。每个事件先落盘，再在返回/异常后更新同一项。
    """

    def __init__(self, delegate: HTTPPost, writer: CaseRecordWriter) -> None:
        self.delegate = delegate
        self.writer = writer
        self.attempts: list[dict[str, object]] = []

    def __call__(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float,
    ) -> bytes:
        event = self.writer.append(
            "模型 HTTP 请求",
            **{
                "请求地址": url,
                "超时秒数": timeout,
                "实际请求体": _decode_json_or_text(body),
            },
        )
        self.attempts.append(event)
        started = perf_counter()
        try:
            # 原样转交鉴权头；它只是不被写入评测记录。
            response = self.delegate(url, headers, body, timeout)
        except Exception as exc:
            event["实际异常"] = _safe_exception_text(exc)
            event["HTTP调用耗时秒数"] = round(perf_counter() - started, 3)
            self._safe_flush()
            raise
        event["实际HTTP响应"] = _decode_json_or_text(response)
        event["HTTP调用耗时秒数"] = round(perf_counter() - started, 3)
        self._safe_flush()
        return response

    def _safe_flush(self) -> None:
        try:
            self.writer.flush()
        except Exception:
            # 记录器不能因为磁盘问题改变核心调用的成功/失败结果。
            pass


def evaluate_file(
    dataset_path: Path,
    output_dir: Path,
    model: str,
    api_base_url: str = DEFAULT_API_BASE_URL,
    *,
    pipeline: object | None = None,
    pipeline_factory: Callable[[], object] | None = None,
    show_progress: bool = True,
) -> list[Path]:
    """运行样例，并为每条舆情生成一份独立、完整的事实记录。

    正常运行时每条样例新建一个后端，从而让记录中的模型调用和 Token 都只属于
    这条样例。``pipeline`` 和 ``pipeline_factory`` 仅供离线测试或特殊注入使用。
    本评测不发送额外的接口预检请求，避免出现不属于任何单条舆情的输出。
    """

    samples = _load_jsonl(dataset_path)
    _prepare_case_output_dir(output_dir)
    filenames = [_safe_file_stem(sample.sample_id) for sample in samples]
    if len(filenames) != len(set(filenames)):
        raise ValueError("案例 id 转为文件名后发生重复，请修改案例 id")

    paths: list[Path] = []
    summaries: list[CaseRunSummary] = []
    run_started = perf_counter()
    for index, sample in enumerate(samples, 1):
        path = output_dir / f"{_safe_file_stem(sample.sample_id)}.json"
        summary = _evaluate_one_sample(
            sample,
            path,
            model,
            api_base_url,
            pipeline=pipeline,
            pipeline_factory=pipeline_factory,
        )
        paths.append(path)
        summaries.append(summary)
        if show_progress:
            _print_case_result(index, len(samples), summary)
    if show_progress:
        _print_evaluation_summary(
            summaries,
            elapsed_seconds=perf_counter() - run_started,
            output_dir=output_dir,
        )
    return paths


def _evaluate_one_sample(
    sample: GoldSample,
    output_path: Path,
    model: str,
    api_base_url: str,
    *,
    pipeline: object | None,
    pipeline_factory: Callable[[], object] | None,
) -> CaseRunSummary:
    news = NewsInput.model_validate(
        sample.model_dump(
            by_alias=True,
            mode="json",
            exclude={"sample_id", "gold_answer"},
        )
    )
    payload: dict[str, object] = {
        "记录格式": RECORD_FORMAT,
        "案例id": sample.sample_id,
        "运行配置": {
            "模型": model,
            "API地址": _safe_api_base_url(api_base_url),
        },
        "输入": news.model_dump(by_alias=True, mode="json"),
        "人工标准答案": sample.gold_answer.model_dump(by_alias=True, mode="json"),
        "执行记录": [],
    }
    writer = CaseRecordWriter(output_path, payload)
    writer.append("输入已读取", **{"实际输入": payload["输入"]})

    recorder: RecordingHTTPPost | None = None
    if pipeline_factory is not None:
        active_pipeline = pipeline_factory()
    elif pipeline is not None:
        active_pipeline = pipeline
    else:
        recorder = RecordingHTTPPost(_post_json, writer)
        active_pipeline = JudicialLitigationPipeline(
            backend=LLMTokenBackend(
                model=model,
                api_base_url=api_base_url,
                http_post=recorder,
            )
        )

    usage_before = _usage_snapshot(active_pipeline)
    started = perf_counter()
    try:
        result = active_pipeline.run(news)  # type: ignore[attr-defined]
    except Exception as exc:
        elapsed_seconds = round(perf_counter() - started, 3)
        usage = _usage_delta(usage_before, _usage_snapshot(active_pipeline))
        writer.append(
            "评测入口捕获到未处理异常",
            **{
                "异常": _safe_exception_text(exc),
                "运行耗时秒数": elapsed_seconds,
            },
        )
        payload["运行结束"] = {
            "状态": "评测入口没有收到流水线最终返回",
            "运行耗时秒数": elapsed_seconds,
            "Token用量": usage,
        }
        writer.flush()
        return CaseRunSummary(
            sample_id=sample.sample_id,
            status="技术失败",
            predicted_level=None,
            gold_level=sample.gold_answer.importance_level.value,
            is_correct=None,
            elapsed_seconds=elapsed_seconds,
            usage=usage,
        )

    if recorder is not None:
        _attach_backend_facts(recorder, active_pipeline)
        _append_response_parsing_facts(writer, recorder.attempts)

    trace = result.trace
    _append_pipeline_facts(writer, news, trace)
    final = result.final.model_dump(by_alias=True, mode="json")
    writer.append("最终返回", **{"流水线实际返回": final})
    predicted = result.final.importance_level
    elapsed_seconds = round(perf_counter() - started, 3)
    usage = _usage_delta(usage_before, _usage_snapshot(active_pipeline))
    payload["人工对照"] = {
        "人工重要性等级": sample.gold_answer.importance_level.value,
        "流水线重要性等级": predicted.value,
        "是否一致": predicted == sample.gold_answer.importance_level,
    }
    payload["运行结束"] = {
        "运行耗时秒数": elapsed_seconds,
        "Token用量": usage,
    }
    writer.flush()
    technical_error = getattr(trace, "technical_error", None)
    status = (
        "技术失败"
        if technical_error
        else "需人工"
        if predicted == ImportanceValue.NEEDS_REVIEW
        else "完成"
    )
    return CaseRunSummary(
        sample_id=sample.sample_id,
        status=status,
        predicted_level=predicted.value,
        gold_level=sample.gold_answer.importance_level.value,
        is_correct=None if technical_error else predicted == sample.gold_answer.importance_level,
        elapsed_seconds=elapsed_seconds,
        usage=usage,
    )


def _print_case_result(index: int, total: int, summary: CaseRunSummary) -> None:
    predicted = summary.predicted_level or "-"
    correctness = (
        "未判断"
        if summary.is_correct is None
        else "正确"
        if summary.is_correct
        else "错误"
    )
    print(
        f"[{index}/{total}] {summary.sample_id} | {summary.status} | "
        f"预测{predicted} | 人工{summary.gold_level} | {correctness} | "
        f"{summary.elapsed_seconds:.1f}秒 | {_format_case_tokens(summary.usage)}"
    )


def _print_evaluation_summary(
    summaries: list[CaseRunSummary],
    *,
    elapsed_seconds: float,
    output_dir: Path,
) -> None:
    total = len(summaries)
    completed = sum(summary.status == "完成" for summary in summaries)
    needs_review = sum(summary.status == "需人工" for summary in summaries)
    technical_failures = sum(summary.status == "技术失败" for summary in summaries)
    correct = sum(summary.is_correct is True for summary in summaries)
    accuracy = correct / total * 100 if total else 0.0
    success_rate = (total - technical_failures) / total * 100 if total else 0.0

    print("\n========== 评测汇总 ==========")
    print(f"总计：{total}条")
    print(f"完成：{completed}条 | 需人工：{needs_review}条 | 技术失败：{technical_failures}条")
    print(f"正确：{correct}条 | 准确率：{accuracy:.1f}%")
    print(f"运行成功率：{success_rate:.1f}%")
    print(f"总耗时：{elapsed_seconds:.1f}秒")
    print(f"总Token：{_format_total_tokens(summaries)}")
    print(f"结果目录：{output_dir}")
    print("==============================")


def _format_case_tokens(usage: dict[str, object]) -> str:
    status = usage.get("统计状态")
    total_tokens = usage.get("总Token数")
    if status == "未返回":
        return "Token未返回"
    if status == "后端不支持" or not isinstance(total_tokens, int):
        return "Token不可用"

    suffix = "（部分）" if status == "部分" else ""
    return f"{total_tokens:,} Token{suffix}"


def _format_total_tokens(summaries: list[CaseRunSummary]) -> str:
    total_tokens = 0
    has_known_usage = False
    has_missing_usage = False
    for summary in summaries:
        status = summary.usage.get("统计状态")
        usage_tokens = summary.usage.get("总Token数")
        if status in {"未返回", "后端不支持", "部分"}:
            has_missing_usage = True
        if status not in {"未返回", "后端不支持"} and isinstance(usage_tokens, int):
            total_tokens += usage_tokens
            has_known_usage = True

    if not has_known_usage:
        return "不可用"
    suffix = "（部分请求未返回）" if has_missing_usage else ""
    return f"{total_tokens:,}{suffix}"


def _attach_backend_facts(recorder: RecordingHTTPPost, pipeline: object) -> None:
    """把核心后端在每次请求后形成的安全元数据附到对应真实 HTTP 尝试。"""

    backend = getattr(pipeline, "backend", None)
    snapshot_method = getattr(backend, "request_log_snapshot", None)
    logs = snapshot_method() if callable(snapshot_method) else ()
    entries = [dict(item) for item in logs if isinstance(item, dict)]
    for index, event in enumerate(recorder.attempts):
        if index < len(entries):
            entry = entries[index]
            event["所属业务步骤"] = entry.get("阶段")
            event["后端请求记录"] = entry
    recorder._safe_flush()


def _append_response_parsing_facts(
    writer: CaseRecordWriter,
    attempts: list[dict[str, object]],
) -> None:
    """按核心相同的 JSON 解析规则，逐项展示模型回复到底发生了什么。"""

    for attempt in attempts:
        raw_response = attempt.get("实际HTTP响应")
        raw_text = _response_text(raw_response)
        if raw_text is None:
            continue
        stage = attempt.get("所属业务步骤")
        writer.append(
            "模型回复与 JSON 解析",
            **{
                "所属业务步骤": stage,
                "对应HTTP请求序号": attempt.get("序号"),
                "解析事实": _analyze_chat_response(raw_text, stage),
            },
        )


def _append_pipeline_facts(writer: CaseRecordWriter, news: NewsInput, trace: object) -> None:
    """只添加该次流水线已经实际走到的步骤；没有执行的谓词等步骤不会出现。"""

    raw_terms = getattr(trace, "raw_terms", None)
    terms = getattr(trace, "terms", None)
    raw_predicates = getattr(trace, "raw_predicates", None)
    predicates = getattr(trace, "predicates", None)
    raw_active_amounts = getattr(trace, "raw_active_amounts", None)
    active_amounts = getattr(trace, "active_amounts", None)
    raw_amount_predicates = getattr(trace, "raw_amount_predicates", None)
    amount_predicates = getattr(trace, "amount_predicates", None)
    evidence_validation = _model_list(getattr(trace, "evidence_validation", []))
    evidence_issues = list(getattr(trace, "evidence_issues", []))

    if news.normalized_event_label != "司法诉讼":
        writer.append("事件标签分流", **{"实际事件标签": news.event_label})

    raw_case_roles = getattr(trace, "raw_case_roles", None)

    if raw_case_roles is not None:
        raw_case_roles_data = _model_data(raw_case_roles)
        raw_terms_data = {
            "article_id": raw_case_roles_data.get("article_id"),
            "subject_mentions": raw_case_roles_data.get("subject_mentions", []),
            "cases": raw_case_roles_data.get("cases", []),
            "amounts": [],
            "other_terms": raw_case_roles_data.get("other_terms", []),
        }
        raw_role_predicates_data = {
            "cases": raw_case_roles_data.get("case_roles", []),
            "amount_relations": [],
        }
        writer.append(
            "第一步案件、主体与角色确认：模型结构化结果",
            **{"模型结构化结果": raw_case_roles_data},
        )
        if terms is not None and predicates is not None:
            writer.append(
                "第一步案件、主体与角色确认：证据核验",
                **{
                    "逐项事实": _term_validation_facts(
                        raw_terms_data,
                        _model_data(terms),
                        evidence_validation,
                        evidence_issues,
                    ),
                    "角色逐项事实": _predicate_validation_facts(
                        raw_role_predicates_data,
                        _model_data(predicates),
                        evidence_validation,
                        evidence_issues,
                    ),
                    "全部证据回查": _records_for_stage(
                        evidence_validation, "第一步案件、主体与角色确认"
                    ),
                    "核验后用于后续分支的事实": _model_data(
                        getattr(trace, "case_roles", None)
                    ),
                },
            )
        raw_terms = None
        raw_predicates = None

    if raw_terms is not None:
        raw_terms_data = _model_data(raw_terms)
        writer.append(
            "第一步案件与主体识别：模型结构化结果",
            **{"模型结构化结果": raw_terms_data},
        )
        if terms is not None:
            writer.append(
                "第一步案件与主体识别：证据核验",
                **{
                    "逐项事实": _term_validation_facts(
                        raw_terms_data,
                        _model_data(terms),
                        evidence_validation,
                        evidence_issues,
                    ),
                    "全部证据回查": _records_for_stage(
                        evidence_validation, "术语提取"
                    ),
                    "实际传给角色判断的数据": _model_data(terms),
                },
            )

    if raw_predicates is not None:
        raw_predicates_data = _model_data(raw_predicates)
        writer.append(
            "第二步角色判断：模型结构化结果",
            **{"模型结构化结果": raw_predicates_data},
        )
        if predicates is not None:
            writer.append(
                "第二步角色判断：证据核验",
                **{
                    "逐项事实": _predicate_validation_facts(
                        raw_predicates_data,
                        _model_data(predicates),
                        evidence_validation,
                        evidence_issues,
                    ),
                    "全部证据回查": _records_for_stage(
                        evidence_validation, "谓词判断"
                    ),
                    "实际传给后续分支的数据": _model_data(predicates),
                },
            )

    passive_case_ids = list(getattr(trace, "passive_short_circuit_case_ids", []))
    if passive_case_ids:
        writer.append(
            "被告确认后的直接定级",
            **{
                "确认被动角色的案件编号": passive_case_ids,
                "实际执行说明": "已确认主体为被动方，直接定为等级3；未执行金额识别或 Z3 规则判断",
                "逐案件实际轨迹": _model_list(getattr(trace, "case_results", [])),
            },
        )
    elif raw_active_amounts is not None:
        raw_active_amounts_data = _model_data(raw_active_amounts)
        writer.append(
            "第二次原告案件金额识别：模型结构化结果",
            **{"模型结构化结果": raw_active_amounts_data},
        )
        if active_amounts is not None and raw_amount_predicates is not None and amount_predicates is not None:
            writer.append(
                "第二次原告案件金额识别：证据与金额关系核验",
                **{
                    "金额逐项事实": _term_validation_facts(
                        raw_active_amounts_data,
                        _model_data(active_amounts),
                        evidence_validation,
                        evidence_issues,
                    ),
                    "金额关系及总额事实": _predicate_validation_facts(
                        _model_data(raw_amount_predicates),
                        _model_data(amount_predicates),
                        evidence_validation,
                        evidence_issues,
                    ),
                    "金额原文证据回查": _records_for_stage(
                        evidence_validation, "第二次原告案件金额识别"
                    ),
                    "金额关系证据回查": _records_for_stage(
                        evidence_validation, "第二次原告案件金额关系核验"
                    ),
                    "实际传给金额规则的数据": _model_data(amount_predicates),
                },
            )

    if getattr(trace, "amount_step_executed", False):
        writer.append(
            "金额处理与 Z3 规则判断",
            **{"逐案件实际轨迹": _model_list(getattr(trace, "case_results", []))},
        )
    elif raw_predicates is not None and not passive_case_ids:
        writer.append(
            "角色规则判断（未执行金额步骤）",
            **{"逐案件实际轨迹": _model_list(getattr(trace, "case_results", []))},
        )

    technical_error = getattr(trace, "technical_error", None)
    if technical_error:
        writer.append("流水线技术异常", **{"实际异常": technical_error})

    issue_classification = getattr(trace, "issue_classification", [])
    if issue_classification:
        writer.append(
            "流水线问题分类",
            **{"实际分类记录": _model_list(issue_classification)},
        )


def _term_validation_facts(
    raw: dict[str, object],
    verified: dict[str, object],
    evidence_records: list[dict[str, object]],
    issues: list[str],
) -> list[dict[str, object]]:
    groups = (
        ("subject_mentions", "mention_id"),
        ("cases", "case_id"),
        ("amounts", "amount_id"),
        ("other_terms", "mention_id"),
    )
    facts: list[dict[str, object]] = []
    for field, identifier in groups:
        verified_items = {
            item.get(identifier): item
            for item in _dict_list(verified.get(field))
            if item.get(identifier) is not None
        }
        for item in _dict_list(raw.get(field)):
            item_id = item.get(identifier)
            item_id_text = str(item_id)
            facts.append(
                {
                    "类别": field,
                    "编号": item_id,
                    "核验前": item,
                    "核验后": verified_items.get(item_id),
                    "实际处理": "保留" if item_id in verified_items else "删除",
                    "对应证据回查": _records_for_item(evidence_records, item_id_text),
                    "对应问题": [issue for issue in issues if issue.startswith(item_id_text)],
                }
            )
    return facts


def _predicate_validation_facts(
    raw: dict[str, object],
    verified: dict[str, object],
    evidence_records: list[dict[str, object]],
    issues: list[str],
) -> list[dict[str, object]]:
    facts: list[dict[str, object]] = []
    verified_cases = {
        item.get("case_id"): item for item in _dict_list(verified.get("cases"))
    }
    for item in _dict_list(raw.get("cases")):
        case_id = str(item.get("case_id"))
        facts.append(
            {
                "类别": "案件谓词",
                "编号": case_id,
                "核验前": item,
                "核验后": verified_cases.get(item.get("case_id")),
                "实际处理": "保留" if item.get("case_id") in verified_cases else "删除",
                "对应证据回查": _records_for_item(evidence_records, case_id),
                "对应问题": [issue for issue in issues if issue.startswith(case_id)],
            }
        )
    verified_relations = {
        (item.get("case_id"), item.get("amount_id")): item
        for item in _dict_list(verified.get("amount_relations"))
    }
    for item in _dict_list(raw.get("amount_relations")):
        key = (item.get("case_id"), item.get("amount_id"))
        label = f"{key[0]}.{key[1]}"
        facts.append(
            {
                "类别": "金额关系谓词",
                "编号": label,
                "核验前": item,
                "核验后": verified_relations.get(key),
                "实际处理": "保留" if key in verified_relations else "删除",
                "对应证据回查": _records_for_item(evidence_records, label),
                "对应问题": [issue for issue in issues if issue.startswith(label)],
            }
        )
    return facts


def _analyze_chat_response(raw_response_text: str, stage: object) -> dict[str, object]:
    """记录 Chat 包装、模型原文、JSON 错误位置和所有可解析对象候选。"""

    facts: dict[str, object] = {"原始HTTP响应文本": raw_response_text}
    try:
        response = json.loads(raw_response_text)
        content = response["choices"][0]["message"]["content"]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        facts["Chat响应读取"] = {
            "是否成功": False,
            "异常类型": type(exc).__name__,
            "异常": str(exc),
        }
        return facts
    if not isinstance(content, str) or not content.strip():
        facts["Chat响应读取"] = {"是否成功": False, "模型内容": content}
        return facts

    cleaned = _unwrap_json_fence(content.strip())
    facts["Chat响应读取"] = {"是否成功": True, "模型原始回复": content}
    facts["JSON解析输入"] = cleaned
    value: object | None = None
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        candidates, top_level = _json_object_candidates(cleaned)
        facts["直接JSON解析"] = _json_error_fact(exc)
        facts["可解析JSON对象候选"] = candidates
        facts["顶层对象候选数量"] = len(top_level)
        if not top_level:
            facts["核心解析结论"] = "模型未返回可解析的 JSON 对象"
        elif len(top_level) != 1:
            facts["核心解析结论"] = "模型未返回唯一且可解析的 JSON 对象"
        else:
            value = top_level[0][2]
            facts["核心解析结论"] = "从唯一嵌入对象取得 JSON 对象"
            facts["取得的JSON对象"] = value
    else:
        facts["直接JSON解析"] = {"是否成功": True, "顶层类型": type(value).__name__}
        if not isinstance(value, dict):
            facts["核心解析结论"] = "模型返回的 JSON 顶层不是对象"
        else:
            facts["核心解析结论"] = "取得 JSON 对象"
            facts["取得的JSON对象"] = value

    if isinstance(value, dict):
        validation = _structure_validation_fact(value, stage)
        if validation:
            facts["结构校验"] = validation
    return facts


def _structure_validation_fact(value: dict[str, object], stage: object) -> dict[str, object]:
    model: type[BaseModel] | None = None
    if stage == "第一步案件、主体与角色确认":
        model = CaseRoleExtractionResult
    elif stage in {"第一步案件与主体识别", "第一步术语识别"}:
        model = TermExtractionResult
    elif stage in {"第二步角色判断", "第二步谓词判断"}:
        model = PredicateExtractionResult
    elif stage == "第二次原告案件金额识别":
        model = ActiveAmountExtractionResult
    if model is None:
        return {}
    try:
        model.model_validate(value)
    except ValidationError as exc:
        return {"是否通过": False, "Pydantic错误明细": exc.errors()}
    return {"是否通过": True}


def _json_object_candidates(
    content: str,
) -> tuple[list[dict[str, object]], list[tuple[int, int, object]]]:
    """复制核心的候选扫描规则，同时保留位置和原文，便于人工核查。"""

    decoder = json.JSONDecoder()
    candidates: list[tuple[int, int, object]] = []
    for start, character in enumerate(content):
        if character != "{":
            continue
        try:
            value, end = decoder.raw_decode(content[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            candidates.append((start, start + end, value))
    top_level = [
        candidate
        for candidate in candidates
        if not any(
            other_start < candidate[0] and candidate[1] <= other_end
            for other_start, other_end, _ in candidates
        )
    ]
    return (
        [
            {
                "起始字符位置": start,
                "结束字符位置": end,
                "对象原文": content[start:end],
            }
            for start, end, _ in candidates
        ],
        top_level,
    )


def _json_error_fact(exc: json.JSONDecodeError) -> dict[str, object]:
    start = max(0, exc.pos - 80)
    end = min(len(exc.doc), exc.pos + 80)
    return {
        "是否成功": False,
        "错误": exc.msg,
        "字符位置": exc.pos,
        "行": exc.lineno,
        "列": exc.colno,
        "错误位置附近文本": exc.doc[start:end],
    }


def _decode_json_or_text(raw: bytes) -> dict[str, object]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {"二进制Base64": base64.b64encode(raw).decode("ascii")}
    try:
        return {"UTF8原文": text, "JSON对象": json.loads(text)}
    except json.JSONDecodeError:
        return {"UTF8原文": text}


def _response_text(value: object) -> str | None:
    if not isinstance(value, dict):
        return None
    text = value.get("UTF8原文")
    return text if isinstance(text, str) else None


def _model_data(value: object) -> dict[str, object]:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return value
    return {"实际值": value}


def _model_list(value: object) -> list[object]:
    if not isinstance(value, list):
        return []
    return [item.model_dump(mode="json") if isinstance(item, BaseModel) else item for item in value]


def _dict_list(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _records_for_stage(
    records: list[dict[str, object]], stage: str
) -> list[dict[str, object]]:
    return [record for record in records if record.get("stage") == stage]


def _records_for_item(
    records: list[dict[str, object]], item_id: str
) -> list[dict[str, object]]:
    return [
        record
        for record in records
        if isinstance(record.get("item"), str)
        and (record["item"] == item_id or record["item"].startswith(item_id + "."))
    ]


def _prepare_case_output_dir(output_dir: Path) -> None:
    """只接受全新的空目录，避免覆盖用户已有的一条舆情记录。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir}不是空目录，请换一个新的输出目录名")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="为每条舆情保存逐步事实记录")
    parser.add_argument("dataset", help="每行一条案例的 JSONL 文件")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="新的空输出目录；每条案例会生成一个同名 JSON 文件",
    )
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
    args = build_parser().parse_args(argv)
    evaluate_file(
        Path(args.dataset).expanduser(),
        Path(args.output_dir).expanduser(),
        args.model,
        args.api_base_url,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
