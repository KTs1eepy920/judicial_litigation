"""原文证据、置信度和互补谓词冲突的安全阀。

LLM 返回的术语和谓词并不直接进入规则引擎。本模块要求每条已知结论都能
在正文中回查；只允许“原文精确匹配”或空白、全半角等格式统一后的匹配，
不会做同义词、语义或模糊匹配。不符合条件的事实会改为 unknown 或被丢弃，
而不是被当作 false。
"""

from __future__ import annotations

import unicodedata

from dataclasses import dataclass

from .models import (
    AmountRelation,
    EvidenceMatchMode,
    EvidenceSource,
    EvidenceValidationRecord,
    PredicateExtractionResult,
    PredicateValue,
    TermExtractionResult,
    TruthValue,
)


@dataclass(frozen=True)
class ArticleText:
    """把标题和正文封装为可按来源查找证据的文章对象。"""

    title: str
    body: str

    def source_text(self, source: EvidenceSource) -> str:
        """按 ``title`` 或 ``body`` 取回对应原文。"""

        return self.title if source == EvidenceSource.TITLE else self.body

    def match(
        self,
        quote: str | None,
        source: EvidenceSource | None,
        *,
        require_body: bool,
    ) -> EvidenceMatchMode:
        """回查一段证据，并返回精确、格式标准化或失败的匹配方式。

        决定等级的事实只接受正文。格式标准化仅包含 Unicode NFKC 和删除
        Unicode 空白字符：不会删除标点、替换词语或改变文字顺序。
        """

        if not quote or source is None or not quote.strip():
            return EvidenceMatchMode.MISSING
        if require_body and source != EvidenceSource.BODY:
            return EvidenceMatchMode.NON_BODY
        source_text = self.source_text(source)
        stripped_quote = quote.strip()
        if stripped_quote in source_text:
            return EvidenceMatchMode.EXACT
        normalized_quote = _normalize_format(stripped_quote)
        if normalized_quote and normalized_quote in _normalize_format(source_text):
            return EvidenceMatchMode.NORMALIZED
        return EvidenceMatchMode.MISSING


def _normalize_format(text: str) -> str:
    """仅统一 Unicode 写法并移除空白，不进行任何语义层面的近似匹配。"""

    normalized = unicodedata.normalize("NFKC", text)
    return "".join(character for character in normalized if not character.isspace())


def _is_match(mode: EvidenceMatchMode) -> bool:
    """判断匹配方式是否代表可用的原文证据。"""

    return mode in {EvidenceMatchMode.EXACT, EvidenceMatchMode.NORMALIZED}


def _record_match(
    records: list[EvidenceValidationRecord] | None,
    *,
    stage: str,
    item: str,
    source: EvidenceSource | None,
    mode: EvidenceMatchMode,
) -> None:
    """把回查方式写入内部轨迹；公开四字段结果不会包含这些记录。"""

    if records is None:
        return
    details = {
        EvidenceMatchMode.EXACT: "证据可在指定原文按原样逐字找到",
        EvidenceMatchMode.NORMALIZED: "证据经 Unicode 与空白格式统一后可在指定原文按原顺序找到",
        EvidenceMatchMode.MISSING: "证据不能在指定原文中找到",
        EvidenceMatchMode.NON_BODY: "决定性事实只接受正文证据，不接受标题证据",
    }
    records.append(
        EvidenceValidationRecord(
            stage=stage,
            item=item,
            source=source,
            match_mode=mode,
            passed=_is_match(mode),
            detail=details[mode],
        )
    )


def _term_evidence_is_valid(
    article: ArticleText,
    *,
    text: str,
    quote: str,
    source: EvidenceSource,
    stage: str,
    item: str,
    require_body: bool,
    records: list[EvidenceValidationRecord] | None,
) -> bool:
    """验证普通术语的最小原文片段和上下文证据。"""

    text_mode = article.match(text, source, require_body=require_body)
    quote_mode = article.match(quote, source, require_body=require_body)
    _record_match(
        records,
        stage=stage,
        item=f"{item}.text",
        source=source,
        mode=text_mode,
    )
    _record_match(
        records,
        stage=stage,
        item=f"{item}.evidence_quote",
        source=source,
        mode=quote_mode,
    )
    return _is_match(text_mode) and _is_match(quote_mode)


def _evidence_problem(label: str, mode: EvidenceMatchMode) -> str:
    """将回查失败转换成适合人工阅读的简短问题说明。"""

    if mode == EvidenceMatchMode.NON_BODY:
        return f"{label}: 决定性证据必须来自正文"
    return f"{label}: 证据不能在原文按原样或格式标准化后找到"


def sanitize_terms(
    result: TermExtractionResult,
    article: ArticleText,
    confidence_threshold: float,
    evidence_validation: list[EvidenceValidationRecord] | None = None,
) -> tuple[TermExtractionResult, list[str]]:
    """过滤第一步术语结果中不可靠的记录。

    主体、案件和金额会参与等级判定，因此只接受正文证据。案件 ``text`` 是
    展示名称，不参与证据否决；真正的案件证据是 ``evidence_quote``。其他术语
    仅用于摘要措辞，可保留标题中的可回查记录。
    """

    issues: list[str] = []

    subject_mentions = []
    for item in result.subject_mentions:
        if item.confidence < confidence_threshold:
            issues.append(f"{item.mention_id}: 术语置信度低于{confidence_threshold}")
            continue
        valid = _term_evidence_is_valid(
            article,
            text=item.text,
            quote=item.context_quote,
            source=item.source,
            stage="术语提取",
            item=item.mention_id,
            require_body=True,
            records=evidence_validation,
        )
        if not valid:
            issues.append(f"{item.mention_id}: 主体术语必须能由正文原文证据支持")
            continue
        subject_mentions.append(item)

    cases = []
    for item in result.cases:
        if item.confidence < confidence_threshold:
            issues.append(f"{item.case_id}: 案件术语置信度低于{confidence_threshold}")
            continue
        mode = article.match(item.evidence_quote, item.source, require_body=True)
        _record_match(
            evidence_validation,
            stage="术语提取",
            item=f"{item.case_id}.evidence_quote",
            source=item.source,
            mode=mode,
        )
        if not _is_match(mode):
            issues.append(_evidence_problem(f"{item.case_id}: 案件证据", mode))
            continue
        cases.append(item)

    amounts = []
    for item in result.amounts:
        if item.confidence < confidence_threshold:
            issues.append(f"{item.amount_id}: 金额术语置信度低于{confidence_threshold}")
            continue
        valid = _term_evidence_is_valid(
            article,
            text=item.text,
            quote=item.context_quote,
            source=item.source,
            stage="术语提取",
            item=item.amount_id,
            require_body=True,
            records=evidence_validation,
        )
        if not valid:
            issues.append(f"{item.amount_id}: 金额术语必须能由正文原文证据支持")
            continue
        amounts.append(item)

    other_terms = []
    for item in result.other_terms:
        if item.confidence < confidence_threshold:
            issues.append(f"{item.mention_id}: 其他术语置信度低于{confidence_threshold}")
            continue
        valid = _term_evidence_is_valid(
            article,
            text=item.text,
            quote=item.context_quote,
            source=item.source,
            stage="术语提取",
            item=item.mention_id,
            require_body=False,
            records=evidence_validation,
        )
        if not valid:
            issues.append(f"{item.mention_id}: 其他术语证据不能在原文中找到")
            continue
        other_terms.append(item)

    return (
        TermExtractionResult(
            article_id=result.article_id,
            subject_mentions=subject_mentions,
            cases=cases,
            amounts=amounts,
            other_terms=other_terms,
        ),
        issues,
    )


def _sanitize_value(
    value: PredicateValue,
    article: ArticleText,
    confidence_threshold: float,
    label: str,
    issues: list[str],
    evidence_validation: list[EvidenceValidationRecord] | None,
) -> PredicateValue:
    """把低置信度、标题证据或无原文证据的已知谓词降级为 unknown。"""

    if value.value == TruthValue.UNKNOWN:
        return value
    if value.confidence < confidence_threshold:
        issues.append(f"{label}: 谓词置信度低于{confidence_threshold}，改为unknown")
        return value.model_copy(update={"value": TruthValue.UNKNOWN})
    mode = article.match(value.evidence_quote, value.source, require_body=True)
    _record_match(
        evidence_validation,
        stage="谓词判断",
        item=label,
        source=value.source,
        mode=mode,
    )
    if not _is_match(mode):
        issues.append(_evidence_problem(label, mode) + "，改为unknown")
        return value.model_copy(update={"value": TruthValue.UNKNOWN})
    return value


def _sanitize_pair(
    positive: PredicateValue,
    negative: PredicateValue,
    article: ArticleText,
    confidence_threshold: float,
    label: str,
    issues: list[str],
    evidence_validation: list[EvidenceValidationRecord] | None,
) -> tuple[PredicateValue, PredicateValue]:
    """校验一对互补谓词，并处理正反两边同时为真的冲突。"""

    positive = _sanitize_value(
        positive,
        article,
        confidence_threshold,
        f"{label}.positive",
        issues,
        evidence_validation,
    )
    negative = _sanitize_value(
        negative,
        article,
        confidence_threshold,
        f"{label}.negative",
        issues,
        evidence_validation,
    )

    if positive.value == TruthValue.TRUE and negative.value == TruthValue.TRUE:
        issues.append(f"{label}: 正反谓词同时为true，均改为unknown")
        return (
            positive.model_copy(update={"value": TruthValue.UNKNOWN}),
            negative.model_copy(update={"value": TruthValue.UNKNOWN}),
        )
    if positive.value == TruthValue.FALSE and negative.value == TruthValue.FALSE:
        issues.append(f"{label}: 正反谓词同时为false，均改为unknown")
        return (
            positive.model_copy(update={"value": TruthValue.UNKNOWN}),
            negative.model_copy(update={"value": TruthValue.UNKNOWN}),
        )
    return positive, negative


def sanitize_predicates(
    result: PredicateExtractionResult,
    terms: TermExtractionResult,
    article: ArticleText,
    confidence_threshold: float,
    evidence_validation: list[EvidenceValidationRecord] | None = None,
) -> tuple[PredicateExtractionResult, list[str]]:
    """过滤第二步谓词和金额关系，确保已知事实均由正文且只引用有效术语。"""

    issues: list[str] = []
    valid_case_ids = {item.case_id for item in terms.cases}
    valid_amount_ids = {item.amount_id for item in terms.amounts}

    cases = []
    for item in result.cases:
        if item.case_id not in valid_case_ids:
            issues.append(f"{item.case_id}: 谓词引用了不存在或无效的案件")
            continue

        direct, not_direct = _sanitize_pair(
            item.is_direct_party,
            item.is_not_direct_party,
            article,
            confidence_threshold,
            f"{item.case_id}.direct_party",
            issues,
            evidence_validation,
        )
        passive, not_passive = _sanitize_pair(
            item.is_passive_party,
            item.is_not_passive_party,
            article,
            confidence_threshold,
            f"{item.case_id}.passive_party",
            issues,
            evidence_validation,
        )
        active, not_active = _sanitize_pair(
            item.is_active_party,
            item.is_not_active_party,
            article,
            confidence_threshold,
            f"{item.case_id}.active_party",
            issues,
            evidence_validation,
        )
        has_total, no_total = _sanitize_pair(
            item.has_explicit_target_claim_total,
            item.no_explicit_target_claim_total_stated,
            article,
            confidence_threshold,
            f"{item.case_id}.explicit_target_claim_total",
            issues,
            evidence_validation,
        )
        cases.append(
            item.model_copy(
                update={
                    "is_direct_party": direct,
                    "is_not_direct_party": not_direct,
                    "is_passive_party": passive,
                    "is_not_passive_party": not_passive,
                    "is_active_party": active,
                    "is_not_active_party": not_active,
                    "has_explicit_target_claim_total": has_total,
                    "no_explicit_target_claim_total_stated": no_total,
                }
            )
        )

    relations: list[AmountRelation] = []
    for relation in result.amount_relations:
        if relation.case_id not in valid_case_ids:
            issues.append(f"{relation.case_id}: 金额关系引用了不存在或无效的案件")
            continue
        if relation.amount_id not in valid_amount_ids:
            issues.append(f"{relation.amount_id}: 金额关系引用了不存在或无效的金额")
            continue
        belongs, not_belongs = _sanitize_pair(
            relation.amount_belongs_to_case,
            relation.amount_does_not_belong_to_case,
            article,
            confidence_threshold,
            f"{relation.case_id}.{relation.amount_id}.belongs_to_case",
            issues,
            evidence_validation,
        )
        is_total, not_total = _sanitize_pair(
            relation.is_explicit_target_claim_total,
            relation.is_not_explicit_target_claim_total,
            article,
            confidence_threshold,
            f"{relation.case_id}.{relation.amount_id}.target_claim_total",
            issues,
            evidence_validation,
        )
        relations.append(
            relation.model_copy(
                update={
                    "amount_belongs_to_case": belongs,
                    "amount_does_not_belong_to_case": not_belongs,
                    "is_explicit_target_claim_total": is_total,
                    "is_not_explicit_target_claim_total": not_total,
                }
            )
        )

    return PredicateExtractionResult(cases=cases, amount_relations=relations), issues
