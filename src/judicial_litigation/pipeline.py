"""司法诉讼重要性判定的总协调器。

本模块按固定次序调度：事件标签拦截 → 术语识别 → 证据过滤 → 谓词判断 →
金额归一化 → Z3 核验 → 多案件汇总 → 模板化输出。它不在本身实现模型调用、
金额算法或逻辑公式，而是负责让每一步只接收上一步已经验证过的数据。
"""

from __future__ import annotations

import re
from collections import Counter

from .evidence import ArticleText, sanitize_predicates, sanitize_terms
from .llm import DEFAULT_MODEL, LLMBackend, LLMTokenBackend
from .logic import CaseFacts, evaluate_case
from .models import (
    ActiveAmountExtractionResult,
    CaseLogicTrace,
    CaseRoleExtractionResult,
    CaseRolePredicateSet,
    CasePredicateSet,
    FinalOutput,
    ImportanceValue,
    NewsInput,
    NormalizedRole,
    PipelineResult,
    PipelineTrace,
    PredicateExtractionResult,
    PredicateValue,
    RoleGroup,
    TermExtractionResult,
    TraceIssue,
    TraceIssueCategory,
    TermType,
    TruthValue,
)
from .money import CaseAmountResult, normalize_case_amount


# 这些词是最终给人阅读时允许使用的具体司法身份。最长的词排在前面，避免
# “原审被告”被过早截成“被告”。它们只用于展示和证据核验，不改变 Z3 的角色分组。
_ROLE_WORDS = {
    RoleGroup.PASSIVE: ("原审被告", "被申请人", "被执行人", "被告"),
    RoleGroup.ACTIVE: ("申请执行人", "原审原告", "申请人", "原告"),
    RoleGroup.OTHER: ("第三人", "案外人"),
    RoleGroup.AMBIGUOUS: ("再审申请人", "被上诉人", "上诉人"),
}

# 最终理由展示的是规则的完整业务条件，而非只有内部编号。数值比较仍只由
# money.py 与 logic.py 完成；这里不重新计算门槛。
_RULE_CONTENT = {
    "R3-1": "当主体作为被告、被申请人、被执行人或原审被告等被动方参与诉讼时，重要性等级为3",
    "R3-2": "当主体作为原告、申请人、申请执行人或原审原告等主动方，且主体为金融机构、正文明确写出主体本人诉请总额不少于5000万元时，重要性等级为3",
    "R3-3": "当主体作为原告、申请人、申请执行人或原审原告等主动方，且主体为国有企业背景的产业公司、正文明确写出主体本人诉请总额不少于1000万元时，重要性等级为3",
    "R3-4": "当主体作为原告、申请人、申请执行人或原审原告等主动方，且主体为民营企业背景的产业公司、正文明确写出主体本人诉请总额不少于300万元时，重要性等级为3",
    "R2-1": "当案件所需角色、主体属性和金额事实均已核验，且没有命中任何等级3规则时，重要性等级为2",
    "REVIEW": "当角色、主体属性、金额或案件归属等判断所需事实缺失或冲突时，不自动给出等级，需人工确认",
}


class JudicialLitigationPipeline:
    """处理一条舆情并产出公开结果与调试轨迹。

    参数：``backend`` 可注入真实第三方模型后端或测试替身；``confidence_threshold``
    是术语和谓词被接受的最低置信度，默认 0.75。
    输出：``PipelineResult``，包含四字段 ``final`` 和完整 ``trace``。
    依赖：LLM 后端、证据模块、金额模块和 Z3 规则模块。
    限制：发生接口、超时或结构解析错误时不重新猜等级，统一返回人工确认。
    """

    def __init__(
        self,
        backend: LLMBackend | None = None,
        confidence_threshold: float = 0.75,
    ) -> None:
        """保存可替换的 LLM 后端和统一置信度阈值。

        未传入 ``backend`` 时才创建 ``LLMTokenBackend``；这样非司法标签或离线
        测试可以注入假后端，不必读取密钥或发起网络请求。
        """

        self.backend = backend or LLMTokenBackend()
        self.confidence_threshold = confidence_threshold

    def run(self, news: NewsInput) -> PipelineResult:
        """执行一条新闻的完整判定流程。

        参数：已通过 ``NewsInput`` 结构校验的舆情。
        返回：公开四字段结果和调试轨迹。
        数据流：非司法标签短路；司法诉讼才依次经过两次 LLM、证据过滤、金额、
        Z3 和整篇汇总。任何技术异常会写进 ``technical_error`` 并转人工确认。
        """

        # 标签短路必须在创建文章、调用模型和建立 Z3 前完成，避免无关事件消耗 API。
        if news.normalized_event_label != "司法诉讼":
            return self._non_judicial_result(news)

        # trace 预先创建：即使第一步接口失败，也能留下模型名和技术失败位置。
        trace = PipelineTrace(
            model=getattr(self.backend, "model", DEFAULT_MODEL),
            confidence_threshold=self.confidence_threshold,
            raw_terms=None,
            terms=None,
            raw_predicates=None,
            predicates=None,
            evidence_issues=[],
            evidence_validation=[],
            issue_classification=[],
            case_results=[],
            technical_error=None,
        )
        # ArticleText 统一管理标题/正文，后续每条证据都通过它做逐字回查。
        article = ArticleText(title=news.title, body=news.body)
        try:
            # 第一次模型调用一次性返回案件、主体和逐案角色；金额刻意不在此时抽取。
            raw_case_roles = self.backend.extract_case_roles(news)
            trace.raw_case_roles = raw_case_roles
            raw_terms = _terms_from_case_roles(raw_case_roles)
            trace.raw_terms = raw_terms
            evidence_start = len(trace.evidence_validation)
            terms, term_issues = sanitize_terms(
                raw_terms,
                article,
                self.confidence_threshold,
                trace.evidence_validation,
            )
            _relabel_evidence_records(
                trace.evidence_validation, evidence_start, "第一步案件、主体与角色确认"
            )
            trace.terms = terms
            trace.evidence_issues.extend(term_issues)

            # 角色谓词来自同一次模型回复，但仍要在本地逐字回查原文证据。
            raw_predicates = _predicates_from_case_roles(raw_case_roles)
            trace.raw_predicates = raw_predicates
            evidence_start = len(trace.evidence_validation)
            predicates, predicate_issues = sanitize_predicates(
                raw_predicates,
                terms,
                article,
                self.confidence_threshold,
                trace.evidence_validation,
            )
            _relabel_evidence_records(
                trace.evidence_validation, evidence_start, "第一步案件、主体与角色确认"
            )
            trace.predicates = predicates
            trace.case_roles = _case_roles_with_verified_facts(raw_case_roles, terms, predicates)
            trace.evidence_issues.extend(predicate_issues)

            decision_terms = terms
            decision_predicates = predicates
            confirmed_roles = _confirmed_case_roles(terms, predicates)
            passive_case_ids = [
                case_id
                for case_id, role in confirmed_roles.items()
                if role in {NormalizedRole.PASSIVE, NormalizedRole.BOTH}
            ]
            if passive_case_ids:
                trace.passive_short_circuit_case_ids = passive_case_ids
                predicate_by_case = {item.case_id: item for item in predicates.cases}
                trace.case_results = [
                    _passive_short_circuit_trace(news, terms, predicate_by_case[case_id])
                    for case_id in passive_case_ids
                ]
            else:
                active_case_ids = [
                    case.case_id
                    for case in terms.cases
                    if confirmed_roles.get(case.case_id) == NormalizedRole.ACTIVE
                ]
                if active_case_ids:
                    raw_active_amounts = self.backend.extract_active_amounts(
                        news, terms, active_case_ids
                    )
                    trace.raw_active_amounts = raw_active_amounts
                    scope_issues = _active_amount_scope_issues(
                        active_case_ids, raw_active_amounts
                    )
                    if scope_issues:
                        raise ValueError("第二次原告案件金额识别返回范围错误：" + "；".join(scope_issues))
                    evidence_start = len(trace.evidence_validation)
                    amount_terms, amount_term_issues = sanitize_terms(
                        TermExtractionResult(
                            article_id=terms.article_id,
                            subject_mentions=[],
                            cases=[],
                            amounts=raw_active_amounts.amounts,
                            other_terms=[],
                        ),
                        article,
                        self.confidence_threshold,
                        trace.evidence_validation,
                    )
                    _relabel_evidence_records(
                        trace.evidence_validation, evidence_start, "第二次原告案件金额识别"
                    )
                    trace.evidence_issues.extend(amount_term_issues)
                    decision_terms = terms.model_copy(update={"amounts": amount_terms.amounts})
                    trace.active_amounts = raw_active_amounts.model_copy(
                        update={"amounts": amount_terms.amounts}
                    )
                    raw_amount_predicates = _active_amount_validation_predicates(
                        predicates, raw_active_amounts
                    )
                    trace.raw_amount_predicates = raw_amount_predicates
                    evidence_start = len(trace.evidence_validation)
                    amount_predicates, amount_predicate_issues = sanitize_predicates(
                        raw_amount_predicates,
                        decision_terms,
                        article,
                        self.confidence_threshold,
                        trace.evidence_validation,
                    )
                    _relabel_evidence_records(
                        trace.evidence_validation, evidence_start, "第二次原告案件金额关系核验"
                    )
                    trace.evidence_issues.extend(amount_predicate_issues)
                    trace.amount_predicates = amount_predicates
                    decision_predicates = _merge_active_amount_predicates(
                        predicates, amount_predicates
                    )
                    trace.amount_step_executed = True
                trace.case_results = self._evaluate_cases(
                    news, decision_terms, decision_predicates, trace
                )
            trace.issue_classification.extend(
                TraceIssue(
                    category=TraceIssueCategory.EVIDENCE_MISSING,
                    detail=issue,
                )
                for issue in trace.evidence_issues
            )
            trace.issue_classification.extend(
                TraceIssue(
                    category=TraceIssueCategory.RULE_AMBIGUOUS,
                    detail=f"{case.case_id}: {detail}",
                )
                for case in trace.case_results
                if case.level == ImportanceValue.NEEDS_REVIEW
                for detail in case.missing_or_conflicting_facts
            )
            final = self._aggregate(news, decision_terms, trace.case_results)
            return PipelineResult(final=final, trace=trace)
        except Exception as exc:
            # 技术异常与业务事实不足不同：前者不能假装成“规则判断为 2”。
            error = _short_error(exc)
            trace.technical_error = error
            classified_evidence = {
                item.detail
                for item in trace.issue_classification
                if item.category == TraceIssueCategory.EVIDENCE_MISSING
            }
            trace.issue_classification.extend(
                TraceIssue(
                    category=TraceIssueCategory.EVIDENCE_MISSING,
                    detail=issue,
                )
                for issue in trace.evidence_issues
                if issue not in classified_evidence
            )
            trace.issue_classification.append(
                TraceIssue(
                    category=TraceIssueCategory.TECHNICAL_FAILURE,
                    detail=error,
                )
            )
            final = FinalOutput(
                事件标签=news.event_label,
                重要性等级=ImportanceValue.NEEDS_REVIEW,
                舆情摘要=_fallback_summary(news),
                判断理由=f"技术处理失败（{error}），未形成业务等级，需人工确认。",
            )
            return PipelineResult(final=final, trace=trace)

    def _evaluate_cases(self, news, terms, predicates, trace) -> list[CaseLogicTrace]:
        """对已识别的每个案件独立完成角色、金额和 Z3 判定。

        参数：新闻权威属性、有效术语、有效谓词和待写入的调试轨迹。
        返回：每个 ``case_id`` 对应的一条 ``CaseLogicTrace``。
        规则：要求每案恰有一组谓词；主动方缺少“主体本人明确诉请总额”时不把
        金额送入 Z3；被动方即使金额缺失也可通过 R3-1 判为等级 3。
        """

        # 先计数而非直接覆盖字典：重复谓词是数据冲突，不能“以后来的为准”。
        predicate_counts = Counter(item.case_id for item in predicates.cases)
        predicate_by_case = {item.case_id: item for item in predicates.cases}
        results: list[CaseLogicTrace] = []

        # 每案独立处理，正是“不同案件金额绝不相加”的第一道隔离边界。
        for case in terms.cases:
            # 未找到输入主体的有效原文指代时，不能仅凭模型谓词认定主体直接涉诉。
            if not terms.subject_mentions:
                results.append(
                    _review_trace(case.case_id, ["第一步没有识别出目标主体的有效直接指代"])
                )
                continue
            if predicate_counts[case.case_id] != 1:
                problem = (
                    "第二步没有返回该案件的谓词"
                    if predicate_counts[case.case_id] == 0
                    else "第二步为同一案件返回了多组谓词"
                )
                results.append(_review_trace(case.case_id, [problem]))
                continue

            # 先从正反谓词归纳角色，再由金额模块只接收当前 case_id 中、明确属于
            # 输入主体本人的单一人民币诉请总额；本金和利息等分项不会被相加。
            case_predicates = predicate_by_case[case.case_id]
            role, role_issues = _derive_role(case_predicates)
            # 具体角色词只从已过滤的第一步角色术语、已核验谓词证据或能在原文
            # 找到的标准角色词中取得。它只影响对外措辞，不参与等级计算。
            verified_role_text = _verified_role_text(
                news,
                terms,
                case_predicates,
                role,
            )
            amount_result = normalize_case_amount(
                case.case_id,
                terms.amounts,
                predicates.amount_relations,
            )
            # 缺失/冲突说明同时传入 Z3 决策和调试轨迹，方便人工知道为什么停下。
            missing = list(role_issues)
            missing.extend(_required_fact_issues(news, role, case_predicates, amount_result))
            # 主动方只有“存在主体本人明确诉请总额”谓词为真时，精确金额才有资格
            # 参与门槛比较；避免仅凭案件中出现的其他金额自动定级。
            logic_amount_yuan = amount_result.amount_yuan
            if role == NormalizedRole.ACTIVE and _pair_state(
                case_predicates.has_explicit_target_claim_total,
                case_predicates.no_explicit_target_claim_total_stated,
            ) is not True:
                logic_amount_yuan = None

            # Z3 只看到已校验事实，不读取原文、也不会替 LLM 补充缺失信息。
            decision = evaluate_case(
                CaseFacts(
                    case_id=case.case_id,
                    role=role,
                    subject_type=news.subject_type,
                    shareholder_background=news.shareholder_background,
                    amount_yuan=logic_amount_yuan,
                    missing_or_conflicting_facts=missing,
                )
            )
            results.append(
                CaseLogicTrace(
                    case_id=case.case_id,
                    role=role,
                    verified_role_text=verified_role_text,
                    level=decision.level,
                    rule_id=decision.rule_id,
                    explanation=decision.explanation,
                    z3_facts=decision.z3_facts,
                    amounts=amount_result.traces,
                    missing_or_conflicting_facts=decision.missing_or_conflicting_facts,
                )
            )

        # 没有有效案件不是等级 2，而是缺少规则核验对象，需要人工确认。
        if not terms.cases:
            trace.evidence_issues.append("第一步没有识别出可核验的诉讼案件")
        return results

    def _aggregate(
        self,
        news: NewsInput,
        terms: TermExtractionResult,
        case_results: list[CaseLogicTrace],
    ) -> FinalOutput:
        """按固定优先级把多个案件汇总为整篇等级。

        参数：原始新闻、有效术语、逐案 Z3 结果。
        返回：仅含四字段的 ``FinalOutput``。
        优先级：任一案件明确为 3 → 整篇为 3；否则任一案件需人工确认 → 整篇
        人工确认；否则全部完整且均非 3 → 整篇为 2。
        """

        # 等级 3 是最高等级；即使另一案件未知，也不影响整篇“至少为 3”的事实。
        level3 = next(
            (item for item in case_results if item.level == ImportanceValue.LEVEL_3),
            None,
        )
        if level3 is not None:
            return FinalOutput(
                事件标签=news.event_label,
                重要性等级=ImportanceValue.LEVEL_3,
                舆情摘要=_case_summary(news, terms, level3),
                判断理由=_final_reason(news, level3),
            )

        # 只有在不存在等级 3 后，未知/冲突案件才阻止整篇自动给等级 2。
        review = next(
            (
                item
                for item in case_results
                if item.level == ImportanceValue.NEEDS_REVIEW
            ),
            None,
        )
        if review is not None or not case_results:
            missing = (
                review.missing_or_conflicting_facts
                if review is not None
                else ["未识别出能够核验的独立诉讼案件"]
            )
            missing_text = "；".join(dict.fromkeys(missing))
            return FinalOutput(
                事件标签=news.event_label,
                重要性等级=ImportanceValue.NEEDS_REVIEW,
                舆情摘要=(
                    _case_summary(news, terms, review)
                    if review is not None
                    else _fallback_summary(news)
                ),
                判断理由=_review_reason(news, review, missing_text),
            )

        # 能走到这里说明所有案件已确定且均未命中 R3；任选一案生成可读摘要即可。
        decisive = case_results[0]
        return FinalOutput(
            事件标签=news.event_label,
            重要性等级=ImportanceValue.LEVEL_2,
            舆情摘要=_case_summary(news, terms, decisive),
            判断理由=_final_reason(news, decisive),
        )

    def _non_judicial_result(self, news: NewsInput) -> PipelineResult:
        """为非司法标签构造不调用 LLM 和 Z3 的固定返回。

        目的：规则库范围之外的事件不应被误写成低重要性，也不应产生无意义的
        模型费用。``trace`` 保持为空，明确表示没有进入司法判定链路。
        """

        final = FinalOutput(
            事件标签=news.event_label,
            重要性等级=ImportanceValue.NO_RULE,
            舆情摘要=_fallback_summary(news),
            判断理由="输入事件标签不是司法诉讼，当前规则库未覆盖",
        )
        trace = PipelineTrace(
            model=getattr(self.backend, "model", DEFAULT_MODEL),
            confidence_threshold=self.confidence_threshold,
            raw_terms=None,
            terms=None,
            raw_predicates=None,
            predicates=None,
            evidence_issues=[],
            evidence_validation=[],
            issue_classification=[],
            case_results=[],
            technical_error=None,
        )
        return PipelineResult(final=final, trace=trace)



def _terms_from_case_roles(result: CaseRoleExtractionResult) -> TermExtractionResult:
    """把一次模型回复中的术语部分转换为既有证据核验输入。"""

    return TermExtractionResult(
        article_id=result.article_id,
        subject_mentions=result.subject_mentions,
        cases=result.cases,
        amounts=[],
        other_terms=result.other_terms,
    )


def _predicates_from_case_roles(result: CaseRoleExtractionResult) -> PredicateExtractionResult:
    """把角色事实转换为规则引擎使用的谓词，金额谓词保持未知。"""

    return PredicateExtractionResult(
        cases=[
            CasePredicateSet(
                case_id=item.case_id,
                role_text=item.role_text,
                role_group=item.role_group,
                is_direct_party=item.is_direct_party,
                is_not_direct_party=item.is_not_direct_party,
                is_passive_party=item.is_passive_party,
                is_not_passive_party=item.is_not_passive_party,
                is_active_party=item.is_active_party,
                is_not_active_party=item.is_not_active_party,
                has_explicit_target_claim_total=_unknown_predicate(),
                no_explicit_target_claim_total_stated=_unknown_predicate(),
            )
            for item in result.case_roles
        ],
        amount_relations=[],
    )


def _case_roles_with_verified_facts(
    raw: CaseRoleExtractionResult,
    terms: TermExtractionResult,
    predicates: PredicateExtractionResult,
) -> CaseRoleExtractionResult:
    """把保留下来的术语和角色事实组成第一次调用的核验后快照。"""

    return raw.model_copy(
        update={
            "subject_mentions": terms.subject_mentions,
            "cases": terms.cases,
            "other_terms": terms.other_terms,
            "case_roles": [
                CaseRolePredicateSet(
                    case_id=item.case_id,
                    role_text=item.role_text,
                    role_group=item.role_group,
                    is_direct_party=item.is_direct_party,
                    is_not_direct_party=item.is_not_direct_party,
                    is_passive_party=item.is_passive_party,
                    is_not_passive_party=item.is_not_passive_party,
                    is_active_party=item.is_active_party,
                    is_not_active_party=item.is_not_active_party,
                )
                for item in predicates.cases
            ],
        }
    )

def _confirmed_case_roles(
    terms: TermExtractionResult,
    predicates: PredicateExtractionResult,
) -> dict[str, NormalizedRole]:
    """仅保留已确认目标主体存在且每案恰有一组角色谓词的角色结论。"""

    if not terms.subject_mentions:
        return {}
    counts = Counter(item.case_id for item in predicates.cases)
    by_case = {item.case_id: item for item in predicates.cases}
    roles: dict[str, NormalizedRole] = {}
    for case in terms.cases:
        if counts[case.case_id] == 1:
            roles[case.case_id] = _derive_role(by_case[case.case_id])[0]
    return roles


def _passive_short_circuit_trace(
    news: NewsInput,
    terms: TermExtractionResult,
    predicates: CasePredicateSet,
) -> CaseLogicTrace:
    """记录被动角色已确认而直接定为等级3的事实，不伪造金额或 Z3 结果。"""

    role, _ = _derive_role(predicates)
    return CaseLogicTrace(
        case_id=predicates.case_id,
        role=role,
        verified_role_text=_verified_role_text(news, terms, predicates, role),
        level=ImportanceValue.LEVEL_3,
        rule_id="R3-1",
        explanation="主体被核验为被动方，按业务规则直接定为等级3；未执行金额识别或 Z3 规则判断",
        z3_facts=[],
        amounts=[],
        missing_or_conflicting_facts=[],
    )


def _active_amount_scope_issues(
    active_case_ids: list[str],
    result: ActiveAmountExtractionResult,
) -> list[str]:
    """检查第二次调用没有越过已确认主动案件的范围。"""

    allowed = set(active_case_ids)
    returned_case_ids = [item.case_id for item in result.case_claim_facts]
    issues: list[str] = []
    if set(returned_case_ids) != allowed or len(returned_case_ids) != len(allowed):
        issues.append("case_claim_facts 必须且只能为每个已确认主动案件返回一条事实")
    amount_ids = {item.amount_id for item in result.amounts}
    for relation in result.amount_relations:
        if relation.case_id not in allowed:
            issues.append(f"{relation.case_id}: 金额关系越过了已确认主动案件范围")
        if relation.amount_id not in amount_ids:
            issues.append(f"{relation.amount_id}: 金额关系引用了未返回的金额")
    return list(dict.fromkeys(issues))


def _unknown_predicate() -> PredicateValue:
    """生成第二次调用未负责的角色谓词占位值，避免重复核验角色事实。"""

    return PredicateValue(
        value=TruthValue.UNKNOWN,
        evidence_quote=None,
        source=None,
        confidence=1.0,
    )


def _active_amount_validation_predicates(
    role_predicates: PredicateExtractionResult,
    active_amounts: ActiveAmountExtractionResult,
) -> PredicateExtractionResult:
    """把第二次调用的金额结果包装为可复用证据校验结构。"""

    fact_by_case = {item.case_id: item for item in active_amounts.case_claim_facts}
    return PredicateExtractionResult(
        cases=[
            case.model_copy(
                update={
                    "has_explicit_target_claim_total": fact_by_case[case.case_id].has_explicit_target_claim_total,
                    "no_explicit_target_claim_total_stated": fact_by_case[case.case_id].no_explicit_target_claim_total_stated,
                }
            )
            for case in role_predicates.cases
            if case.case_id in fact_by_case
        ],
        amount_relations=active_amounts.amount_relations,
    )


def _merge_active_amount_predicates(
    role_predicates: PredicateExtractionResult,
    amount_predicates: PredicateExtractionResult,
) -> PredicateExtractionResult:
    """保留第二步角色，只用第二次调用已核验金额事实覆盖主动案件。"""

    fact_by_case = {item.case_id: item for item in amount_predicates.cases}
    return PredicateExtractionResult(
        cases=[
            case.model_copy(
                update={
                    "has_explicit_target_claim_total": fact_by_case[case.case_id].has_explicit_target_claim_total,
                    "no_explicit_target_claim_total_stated": fact_by_case[case.case_id].no_explicit_target_claim_total_stated,
                }
            )
            if case.case_id in fact_by_case
            else case
            for case in role_predicates.cases
        ],
        amount_relations=amount_predicates.amount_relations,
    )


def _relabel_evidence_records(records: list, start: int, stage: str) -> None:
    """把复用校验器新写入的事实记录标记为真实执行步骤。"""

    for index in range(start, len(records)):
        records[index] = records[index].model_copy(update={"stage": stage})


def _derive_role(case: CasePredicateSet) -> tuple[NormalizedRole, list[str]]:
    """把直接当事人、主动、被动三对谓词归纳为唯一角色状态。

    返回：可送入 Z3 的 ``NormalizedRole`` 及冲突/缺失说明。
    规则：直接当事人否定与主动/被动肯定同时出现时视为冲突；同案主动、被动
    都为真时保留 ``BOTH``，后续按被动规则 R3-1 优先；上诉人等歧义角色转人工。
    """

    # 每对互补谓词先压缩为 True、False 或 None，None 代表仍然未知或仍有冲突。
    direct = _pair_state(case.is_direct_party, case.is_not_direct_party)
    passive = _pair_state(case.is_passive_party, case.is_not_passive_party)
    active = _pair_state(case.is_active_party, case.is_not_active_party)
    issues: list[str] = []

    if direct is False and (passive is True or active is True):
        return NormalizedRole.UNKNOWN, ["直接当事人谓词与角色谓词冲突"]
    if direct is False:
        return NormalizedRole.UNKNOWN, ["已明确证明输入主体不是该案件的直接诉讼当事人"]
    if direct is not True:
        return NormalizedRole.UNKNOWN, ["无法确认主体是否为该案件的直接诉讼当事人"]
    if passive is True and active is True:
        return NormalizedRole.BOTH, []
    if passive is True:
        return NormalizedRole.PASSIVE, []
    if active is True:
        return NormalizedRole.ACTIVE, []
    if (
        passive is False
        and active is False
        and case.role_group == RoleGroup.OTHER
    ):
        return NormalizedRole.OTHER, []
    if case.role_group == RoleGroup.AMBIGUOUS:
        issues.append("只有上诉人、被上诉人或再审申请人等歧义角色，无法还原原审身份")
    else:
        issues.append("无法确定主体在案件中属于主动、被动还是其他角色")
    return NormalizedRole.UNKNOWN, issues


def _pair_state(positive: PredicateValue, negative: PredicateValue) -> bool | None:
    """将一正一反两个谓词还原为三值布尔状态。

    例如正向 true 或反向 false 都证明“是”；正向 false 或反向 true 都证明
    “不是”。两边同时指向相反答案，或都 unknown 时返回 ``None``。
    """

    positive_true = (
        positive.value == TruthValue.TRUE or negative.value == TruthValue.FALSE
    )
    negative_true = (
        negative.value == TruthValue.TRUE or positive.value == TruthValue.FALSE
    )
    if positive_true and not negative_true:
        return True
    if negative_true and not positive_true:
        return False
    return None


def _required_fact_issues(
    news: NewsInput,
    role: NormalizedRole,
    case: CasePredicateSet,
    amount: CaseAmountResult,
) -> list[str]:
    """列出主动角色自动判定所缺少的必要事实。

    被动和其他明确角色不依赖金额门槛，直接返回空列表；主动角色则要求主体
    类型、产业公司股东背景、主体本人明确诉请总额谓词和可归一化金额。明确非
    直接当事人已在角色归纳阶段转为人工确认。
    """

    # 这些角色不能通过金额规则命中 R3-2 至 R3-4，因此金额缺失不阻塞其判断。
    if role in {
        NormalizedRole.BOTH,
        NormalizedRole.PASSIVE,
        NormalizedRole.OTHER,
    }:
        return []
    issues: list[str] = []
    if role == NormalizedRole.UNKNOWN:
        return issues
    if news.subject_type is None:
        issues.append("主动角色缺少主体类型")
    elif news.subject_type.value == "产业公司" and news.shareholder_background is None:
        issues.append("产业公司缺少股东背景")

    has_total = _pair_state(
        case.has_explicit_target_claim_total,
        case.no_explicit_target_claim_total_stated,
    )
    if has_total is not True:
        issues.append("主动角色缺少主体本人明确诉请总额事实")
    if amount.amount_yuan is None:
        issues.extend(amount.issues or ["主体本人明确诉请总额无法归一化或无法关联到本案件"])
    return list(dict.fromkeys(issues))


def _review_trace(case_id: str, issues: list[str]) -> CaseLogicTrace:
    """为缺少唯一谓词集合的案件生成统一的人工确认轨迹。"""

    return CaseLogicTrace(
        case_id=case_id,
        role=NormalizedRole.UNKNOWN,
        verified_role_text=None,
        level=ImportanceValue.NEEDS_REVIEW,
        rule_id="REVIEW",
        explanation="案件缺少唯一、完整的谓词集合",
        z3_facts=[],
        amounts=[],
        missing_or_conflicting_facts=issues,
    )


def _case_summary(
    news: NewsInput,
    terms: TermExtractionResult,
    result: CaseLogicTrace | None,
) -> str:
    """用已核验术语和决定性案件拼出摘要，不额外调用 LLM。

    优先使用案由、阶段和诉请总额；没有相应术语时退回案件文本或标题/正文。
    这样摘要中的业务事实全部可以回溯到前面的有效术语或输入字段。
    """

    if result is None:
        return _fallback_summary(news)
    # 只找当前决定性案件，避免把另一案件的案由、阶段或金额写进摘要。
    case = next((item for item in terms.cases if item.case_id == result.case_id), None)
    case_text = case.text if case else "相关诉讼案件"
    cause = _term_text(terms, result.case_id, TermType.CASE_CAUSE)
    stage = _term_text(terms, result.case_id, TermType.STAGE)
    role_prefix = _summary_role_prefix(result)
    parts = [f"{news.subject.strip()}{role_prefix}涉及{cause or case_text}"]
    if stage:
        parts.append(stage)
    if result.amounts:
        # 只有经过“主体本人明确诉请总额”资格核验的金额会出现在轨迹中。
        parts.append(f"文中明确诉请总额为{result.amounts[0].original_text}")
    return "，".join(parts) + "。"


def _verified_role_text(
    news: NewsInput,
    terms: TermExtractionResult,
    case: CasePredicateSet,
    role: NormalizedRole,
) -> str | None:
    """为一个已归纳角色找到可展示的具体司法身份词。

    参数：原始新闻、已通过证据过滤的术语、该案谓词和归纳角色。
    返回：如 ``被告``、``原告``、``第三人`` 或 ``上诉人`` 的具体词；同案
    同时主动/被动时返回 ``原告和被告``。没有可逐字回查的角色词则返回 ``None``。
    数据规则：优先扫描第一步中已核验的 ``ROLE`` 术语和已核验谓词证据；仅在
    人工确认的歧义角色场景，才可退回到仍能在新闻原文找到的模型角色词。
    限制：本函数不参与 Z3 定级，不能因为展示词缺失而猜测或改写案件等级。
    """

    # 第一层来源：第一步角色术语已经经过 ``sanitize_terms`` 的逐字回查，最适合
    # 用于最终展示。第二层来源：已知谓词的证据同样已经过 ``sanitize_predicates``。
    sources = [
        term.text
        for term in terms.other_terms
        if term.case_id == case.case_id and term.term_type == TermType.ROLE
    ]
    sources.extend(
        value.evidence_quote or ""
        for value in (
            case.is_passive_party,
            case.is_not_passive_party,
            case.is_active_party,
            case.is_not_active_party,
        )
        if value.value != TruthValue.UNKNOWN
    )

    def find(group: RoleGroup) -> str | None:
        for source in sources:
            word = _role_word_in_text(source, group)
            if word:
                return word
        return None

    if role == NormalizedRole.BOTH:
        active = find(RoleGroup.ACTIVE)
        passive = find(RoleGroup.PASSIVE)
        if active and passive:
            return f"{active}和{passive}"
        return active or passive
    if role == NormalizedRole.PASSIVE:
        return find(RoleGroup.PASSIVE)
    if role == NormalizedRole.ACTIVE:
        return find(RoleGroup.ACTIVE)
    if role == NormalizedRole.OTHER:
        return find(RoleGroup.OTHER)

    # 对“上诉人”等歧义角色，最终一定会转人工确认；仍尽量把原文中的具体身份
    # 告诉人工。此回退要求角色词同时属于固定词典且能在标题或正文逐字找到。
    if case.role_group == RoleGroup.AMBIGUOUS and case.role_text:
        raw_role = case.role_text.strip()
        if raw_role in (news.title + news.body):
            return _role_word_in_text(raw_role, RoleGroup.AMBIGUOUS)
    return None


def _role_word_in_text(text: str, group: RoleGroup) -> str | None:
    """从一段已回查文本中找出一个指定分组的标准具体角色词。"""

    for word in _ROLE_WORDS.get(group, ()):
        # “被申请人”和“再审申请人”都含有“申请人”三个字，但不能因此被误写为
        # 主动方申请人。先去掉这些更具体、且属于其他分组的长词，再检查通用词。
        candidate = text
        if group == RoleGroup.ACTIVE and word == "申请人":
            candidate = candidate.replace("被申请人", "").replace("再审申请人", "")
        if word in candidate:
            return word
    return None


def _summary_role_prefix(result: CaseLogicTrace) -> str:
    """把具体角色词改写成摘要中的短语；缺失时才退回旧的概括措辞。"""

    if result.verified_role_text:
        if result.role == NormalizedRole.BOTH:
            return f"同时作为{result.verified_role_text}"
        return f"作为{result.verified_role_text}"
    return {
        NormalizedRole.BOTH: "同时具有主动和被动身份",
        NormalizedRole.PASSIVE: "作为被动方",
        NormalizedRole.ACTIVE: "作为主动方",
        NormalizedRole.OTHER: "作为其他诉讼参与方",
        NormalizedRole.UNKNOWN: "诉讼角色尚不明确",
    }[result.role]


def _role_sentence(news: NewsInput, result: CaseLogicTrace) -> str:
    """生成理由开头的具体角色陈述，供等级2、3和人工确认共用。"""

    subject = news.subject.strip()
    if result.verified_role_text:
        if result.role == NormalizedRole.BOTH:
            return f"主体{subject}在案件中同时作为{result.verified_role_text}"
        return f"主体{subject}在案件中作为{result.verified_role_text}"
    return f"主体{subject}在案件中的具体诉讼角色未能从已核验事实中确认"


def _final_reason(news: NewsInput, result: CaseLogicTrace) -> str:
    """按已命中的 R3 或 R2 规则拼出完整、可读且不改写事实的最终理由。

    判断理由固定包含：本案具体角色、规则编号、规则完整条件和本案已满足事实。
    ``result`` 已由 Z3 唯一证明，因此这里仅展示，不重新作任何等级推理。
    """

    rule = _RULE_CONTENT[result.rule_id]
    role_sentence = _role_sentence(news, result)
    amount_text = (
        f"；正文明确写出的主体本人诉请总额为{result.amounts[0].original_text}"
        if result.amounts
        else ""
    )
    if result.rule_id == "R3-1":
        facts = f"本案已核验主体是直接当事人，且具体身份为{result.verified_role_text or '被动方'}"
    elif result.rule_id == "R3-2":
        facts = f"本案已核验主体类型为金融机构{amount_text}，达到5000万元门槛"
    elif result.rule_id == "R3-3":
        facts = f"本案已核验主体为国有企业背景的产业公司{amount_text}，达到1000万元门槛"
    elif result.rule_id == "R3-4":
        facts = f"本案已核验主体为民营企业背景的产业公司{amount_text}，达到300万元门槛"
    else:  # R2-1
        facts = f"本案所需事实均已核验；{result.explanation}"
    return (
        f"{role_sentence}。命中规则{result.rule_id}：{rule}。"
        f"{facts}，因此整篇舆情的重要性等级为{result.level.value}。"
    )


def _review_reason(
    news: NewsInput,
    result: CaseLogicTrace | None,
    missing_text: str,
) -> str:
    """为需人工确认结果说明具体角色（若有）和 REVIEW 规则的停止原因。"""

    role_prefix = f"{_role_sentence(news, result)}。" if result is not None else ""
    return (
        f"{role_prefix}规则REVIEW：{_RULE_CONTENT['REVIEW']}。"
        f"当前规则无法唯一确定等级：{missing_text}，需人工确认。"
    )


def _term_text(
    terms: TermExtractionResult,
    case_id: str,
    term_type: TermType,
) -> str | None:
    """从某案件的辅助术语中取第一个指定类型文本，例如案由或阶段。"""

    item = next(
        (
            term
            for term in terms.other_terms
            if term.case_id == case_id and term.term_type == term_type
        ),
        None,
    )
    return item.text if item else None


def _fallback_summary(news: NewsInput, limit: int = 120) -> str:
    """在无法形成案件摘要时，使用标题或正文前 120 个字符作为保底摘要。

    会压缩连续空白，避免从网页复制的换行使最终 JSON 难以阅读。
    """

    source = news.title.strip() or news.body.strip()
    compact = re.sub(r"\s+", " ", source)
    return compact if len(compact) <= limit else compact[:limit] + "……"


def _short_error(exc: Exception) -> str:
    """把异常压缩为可公开显示的短文本，避免泄漏长请求内容或敏感配置。"""

    message = str(exc).replace("\n", " ").strip()
    if len(message) > 260:
        message = message[:257] + "..."
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__
