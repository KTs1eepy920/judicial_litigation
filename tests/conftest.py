from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from judicial_litigation.models import (
    ActiveAmountExtractionResult,
    ActiveCaseClaimFact,
    AmountMention,
    AmountRelation,
    CaseMention,
    CasePredicateSet,
    EvidenceSource,
    CaseRoleExtractionResult,
    CaseRolePredicateSet,
    PredicateExtractionResult,
    PredicateValue,
    RoleGroup,
    TermMention,
    TermType,
    TermExtractionResult,
    TruthValue,
)


@dataclass
class FakeBackend:
    terms: TermExtractionResult
    predicates: PredicateExtractionResult
    model: str = "fake-model"
    calls: list[str] = field(default_factory=list)

    def extract_case_roles(self, news):
        self.calls.append("案件、主体与角色确认")
        return CaseRoleExtractionResult(
            article_id=self.terms.article_id,
            subject_mentions=self.terms.subject_mentions,
            cases=self.terms.cases,
            other_terms=self.terms.other_terms,
            case_roles=[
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
                for item in self.predicates.cases
            ],
        )


    def classify_predicates(self, news, terms):
        self.calls.append("角色判断")
        unknown = value(TruthValue.UNKNOWN, "")
        return PredicateExtractionResult(
            cases=[
                item.model_copy(
                    update={
                        "has_explicit_target_claim_total": unknown,
                        "no_explicit_target_claim_total_stated": unknown,
                    }
                )
                for item in self.predicates.cases
            ],
            amount_relations=[],
        )

    def extract_active_amounts(self, news, terms, active_case_ids):
        self.calls.append("原告案件金额识别")
        allowed = set(active_case_ids)
        relations = [
            item
            for item in self.predicates.amount_relations
            if item.case_id in allowed
        ]
        amount_ids = {item.amount_id for item in relations}
        facts = []
        for item in self.predicates.cases:
            if item.case_id not in allowed:
                continue
            facts.append(
                ActiveCaseClaimFact(
                    case_id=item.case_id,
                    has_explicit_target_claim_total=item.has_explicit_target_claim_total,
                    no_explicit_target_claim_total_stated=item.no_explicit_target_claim_total_stated,
                )
            )
        return ActiveAmountExtractionResult(
            amounts=[item for item in self.terms.amounts if item.amount_id in amount_ids],
            case_claim_facts=facts,
            amount_relations=relations,
        )


class FailingBackend:
    model = "fake-failing-model"

    def extract_case_roles(self, news):
        raise TimeoutError("模拟超时")


    def classify_predicates(self, news, terms):
        raise AssertionError("不应到达第二步")

    def extract_active_amounts(self, news, terms, active_case_ids):
        raise AssertionError("不应到达第二次调用")


def value(state: TruthValue, evidence: str, confidence: float = 0.99) -> PredicateValue:
    if state == TruthValue.UNKNOWN:
        return PredicateValue(
            value=state,
            evidence_quote=None,
            source=None,
            confidence=confidence,
        )
    return PredicateValue(
        value=state,
        evidence_quote=evidence,
        source=EvidenceSource.BODY,
        confidence=confidence,
    )


def pair(state: bool | None, evidence: str) -> tuple[PredicateValue, PredicateValue]:
    if state is True:
        return value(TruthValue.TRUE, evidence), value(TruthValue.FALSE, evidence)
    if state is False:
        return value(TruthValue.FALSE, evidence), value(TruthValue.TRUE, evidence)
    return value(TruthValue.UNKNOWN, evidence), value(TruthValue.UNKNOWN, evidence)


def make_case_predicate(
    case_id: str,
    evidence: str,
    role: str,
    has_explicit_target_total: bool | None,
    direct: bool | None = True,
) -> CasePredicateSet:
    direct_pair = pair(direct, evidence)
    passive_pair = pair(True if role == "passive" else False if role in {"active", "other"} else None, evidence)
    active_pair = pair(True if role == "active" else False if role in {"passive", "other"} else None, evidence)
    amount_pair = pair(has_explicit_target_total, evidence)
    role_group = {
        "passive": RoleGroup.PASSIVE,
        "active": RoleGroup.ACTIVE,
        "other": RoleGroup.OTHER,
        "ambiguous": RoleGroup.AMBIGUOUS,
        "unknown": RoleGroup.UNKNOWN,
    }[role]
    return CasePredicateSet(
        case_id=case_id,
        role_text={
            "passive": "被告",
            "active": "原告",
            "other": "第三人",
            "ambiguous": "上诉人",
            "unknown": None,
        }[role],
        role_group=role_group,
        is_direct_party=direct_pair[0],
        is_not_direct_party=direct_pair[1],
        is_passive_party=passive_pair[0],
        is_not_passive_party=passive_pair[1],
        is_active_party=active_pair[0],
        is_not_active_party=active_pair[1],
        has_explicit_target_claim_total=amount_pair[0],
        no_explicit_target_claim_total_stated=amount_pair[1],
    )


def make_backend(
    body: str,
    case_roles: list[str],
    case_amounts: list[list[tuple[str, bool]]] | None = None,
    direct_states: list[bool | None] | None = None,
) -> FakeBackend:
    case_amounts = case_amounts or [[] for _ in case_roles]
    direct_states = direct_states or [True for _ in case_roles]
    cases = []
    amount_mentions = []
    predicates = []
    relations = []
    amount_number = 1
    for index, role in enumerate(case_roles, 1):
        case_id = f"case_{index}"
        cases.append(
            CaseMention(
                case_id=case_id,
                text="合同纠纷",
                source=EvidenceSource.BODY,
                evidence_quote=body,
                confidence=0.99,
            )
        )
        # 元组中的布尔值表示该原文金额是否被第二步明确核验为“输入主体本人
        # 的诉请总额”；false 用于模拟本金、利息、对方金额等不能参与门槛判断的值。
        has_explicit_target_total = any(
            is_target_total for _, is_target_total in case_amounts[index - 1]
        )
        predicates.append(
            make_case_predicate(
                case_id,
                body,
                role,
                has_explicit_target_total,
                direct_states[index - 1],
            )
        )
        for amount_text, is_target_total in case_amounts[index - 1]:
            amount_id = f"amount_{amount_number}"
            amount_number += 1
            amount_mentions.append(
                AmountMention(
                    amount_id=amount_id,
                    text=amount_text,
                    source=EvidenceSource.BODY,
                    context_quote=body,
                    confidence=0.99,
                )
            )
            belongs_pair = pair(True, body)
            target_total_pair = pair(is_target_total, body)
            relations.append(
                AmountRelation(
                    case_id=case_id,
                    amount_id=amount_id,
                    amount_belongs_to_case=belongs_pair[0],
                    amount_does_not_belong_to_case=belongs_pair[1],
                    is_explicit_target_claim_total=target_total_pair[0],
                    is_not_explicit_target_claim_total=target_total_pair[1],
                )
            )

    terms = TermExtractionResult(
        article_id="article_000000000000",
        subject_mentions=[
            TermMention(
                mention_id="mention_1",
                term_type=TermType.SUBJECT,
                case_id=None,
                text="甲公司",
                source=EvidenceSource.BODY,
                context_quote=body,
                confidence=0.99,
            )
        ],
        cases=cases,
        amounts=amount_mentions,
        other_terms=[],
    )
    return FakeBackend(
        terms=terms,
        predicates=PredicateExtractionResult(cases=predicates, amount_relations=relations),
    )


@pytest.fixture
def helpers():
    return {
        "FakeBackend": FakeBackend,
        "FailingBackend": FailingBackend,
        "make_backend": make_backend,
        "make_case_predicate": make_case_predicate,
        "pair": pair,
        "value": value,
    }
