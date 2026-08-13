from __future__ import annotations

import pytest

from judicial_litigation.models import (
    EvidenceMatchMode,
    EvidenceSource,
    ImportanceValue,
    NewsInput,
    SubjectType,
    ShareholderBackground,
    TruthValue,
)
from judicial_litigation.pipeline import JudicialLitigationPipeline


def news(
    body: str,
    subject_type: str | None = "金融机构",
    background: str | None = None,
    label: str = "司法诉讼",
) -> NewsInput:
    return NewsInput.model_validate(
        {
            "标题": "诉讼公告",
            "正文": body,
            "主体": "甲公司",
            "事件标签": label,
            "主体类型": subject_type,
            "股东背景": background,
        }
    )


def run(sample: NewsInput, backend) -> ImportanceValue:
    return JudicialLitigationPipeline(backend=backend).run(sample).final.importance_level


def test_non_judicial_label_exits_without_calling_llm(helpers):
    class MustNotRun:
        model = "must-not-run"

        def extract_terms(self, news):
            raise AssertionError("非司法标签不应调用LLM")

    sample = news("公司发布经营公告。", label="经营事项")
    result = JudicialLitigationPipeline(backend=MustNotRun()).run(sample)
    assert result.final.importance_level == ImportanceValue.NO_RULE
    assert result.final.model_dump(by_alias=True, mode="json").keys() == {
        "事件标签", "重要性等级", "舆情摘要", "判断理由"
    }


def test_passive_party_is_level3_without_amount(helpers):
    body = "甲公司作为被告涉及合同纠纷，法院已受理。"
    backend = helpers["make_backend"](body, ["passive"])
    result = JudicialLitigationPipeline(backend=backend).run(news(body))

    assert result.final.importance_level == ImportanceValue.LEVEL_3
    assert backend.calls == ["案件、主体与角色确认"]
    assert result.trace.passive_short_circuit_case_ids == ["case_1"]
    assert result.trace.amount_step_executed is False


def test_final_output_uses_specific_defendant_role_and_full_r31_rule(helpers):
    """最终摘要和理由必须展示“被告”及 R3-1 的完整业务条件。"""

    body = "甲公司作为被告涉及合同纠纷，法院已受理。"
    result = JudicialLitigationPipeline(
        backend=helpers["make_backend"](body, ["passive"])
    ).run(news(body))

    assert result.final.summary == "甲公司作为被告涉及合同纠纷。"
    assert "主体甲公司在案件中作为被告" in result.final.reason
    assert "命中规则R3-1" in result.final.reason
    assert "当主体作为被告、被申请人、被执行人或原审被告等被动方参与诉讼时" in result.final.reason
    assert result.trace.case_results[0].verified_role_text == "被告"


def test_final_output_preserves_respondent_instead_of_generic_passive_role(helpers):
    """被申请人不能因“被动方”分组而在对外结果中被写成笼统角色。"""

    body = "甲公司作为被申请人参与合同纠纷。"
    result = JudicialLitigationPipeline(
        backend=helpers["make_backend"](body, ["passive"])
    ).run(news(body))

    assert "作为被申请人" in result.final.summary
    assert "主体甲公司在案件中作为被申请人" in result.final.reason
    assert "作为申请人" not in result.final.reason


def test_final_output_uses_specific_active_role_and_full_threshold_rule(helpers):
    """主动方理由要展示“原告”、R3-2 条件和实际已核验诉请总额。"""

    body = "甲公司作为原告就合同纠纷起诉，请求支付5000万元。"
    backend = helpers["make_backend"](body, ["active"], [[("5000万元", True)]])
    result = JudicialLitigationPipeline(backend=backend).run(news(body, "金融机构"))

    assert result.final.importance_level == ImportanceValue.LEVEL_3
    assert backend.calls == ["案件、主体与角色确认", "原告案件金额识别"]
    assert result.trace.amount_step_executed is True
    assert [item.amount_id for item in result.trace.active_amounts.amounts] == ["amount_1"]
    assert "作为原告" in result.final.summary
    assert "主体甲公司在案件中作为原告" in result.final.reason
    assert "命中规则R3-2" in result.final.reason
    assert "主体为金融机构" in result.final.reason
    assert "主体本人诉请总额为5000万元" in result.final.reason


def test_final_output_uses_specific_other_role_and_full_level2_rule(helpers):
    """第三人等其他角色不命中 R3 时，仍应在等级2结果中保留具体身份。"""

    body = "甲公司作为第三人参与合同纠纷。"
    result = JudicialLitigationPipeline(
        backend=helpers["make_backend"](body, ["other"])
    ).run(news(body))

    assert result.final.importance_level == ImportanceValue.LEVEL_2
    assert "作为第三人" in result.final.summary
    assert "主体甲公司在案件中作为第三人" in result.final.reason
    assert "命中规则R2-1" in result.final.reason
    assert "当案件所需角色、主体属性和金额事实均已核验" in result.final.reason


def test_ambiguous_role_is_shown_in_review_output(helpers):
    """上诉人等歧义角色进入人工确认时，也必须展示原文具体身份。"""

    body = "甲公司作为上诉人参与合同纠纷二审。"
    result = JudicialLitigationPipeline(
        backend=helpers["make_backend"](body, ["ambiguous"])
    ).run(news(body))

    assert result.final.importance_level == ImportanceValue.NEEDS_REVIEW
    assert "作为上诉人" in result.final.summary
    assert "主体甲公司在案件中作为上诉人" in result.final.reason
    assert "规则REVIEW" in result.final.reason


def test_passive_role_wins_when_subject_is_both_active_and_passive(helpers):
    body = "甲公司在同一合同纠纷中同时为原告和被告。"
    backend = helpers["make_backend"](body, ["passive"])
    active_pair = helpers["pair"](True, body)
    backend.predicates.cases[0].is_active_party = active_pair[0]
    backend.predicates.cases[0].is_not_active_party = active_pair[1]
    result = JudicialLitigationPipeline(backend=backend).run(news(body))
    assert result.final.importance_level == ImportanceValue.LEVEL_3
    assert "同时作为原告和被告" in result.final.summary
    assert "同时作为原告和被告" in result.final.reason
    assert "命中规则R3-1" in result.final.reason


@pytest.mark.parametrize(
    ("subject_type", "background", "amount", "expected"),
    [
        ("金融机构", None, "5000万元", ImportanceValue.LEVEL_3),
        ("金融机构", None, "4999.99万元", ImportanceValue.LEVEL_2),
        ("产业公司", "国有企业", "1000万元", ImportanceValue.LEVEL_3),
        ("产业公司", "国有企业", "999.99万元", ImportanceValue.LEVEL_2),
        ("产业公司", "民营企业", "300万元", ImportanceValue.LEVEL_3),
        ("产业公司", "民营企业", "299.99万元", ImportanceValue.LEVEL_2),
    ],
)
def test_active_party_threshold_boundaries(
    helpers, subject_type, background, amount, expected
):
    body = f"甲公司作为原告就合同纠纷起诉，请求支付{amount}。"
    backend = helpers["make_backend"](
        body,
        ["active"],
        [[(amount, True)]],
    )
    assert run(news(body, subject_type, background), backend) == expected


def test_active_party_missing_amount_requires_review(helpers):
    body = "甲公司作为原告提起合同纠纷诉讼，金额未披露。"
    backend = helpers["make_backend"](body, ["active"])
    assert run(news(body), backend) == ImportanceValue.NEEDS_REVIEW


def test_active_party_missing_subject_type_requires_review(helpers):
    body = "甲公司作为原告就合同纠纷起诉，请求支付5000万元。"
    backend = helpers["make_backend"](
        body, ["active"], [[("5000万元", True)]]
    )
    assert run(news(body, None), backend) == ImportanceValue.NEEDS_REVIEW


def test_industrial_company_missing_background_requires_review(helpers):
    body = "甲公司作为原告就合同纠纷起诉，请求支付1000万元。"
    backend = helpers["make_backend"](
        body, ["active"], [[("1000万元", True)]]
    )
    assert run(news(body, "产业公司", None), backend) == ImportanceValue.NEEDS_REVIEW


def test_ambiguous_role_requires_review(helpers):
    body = "甲公司作为上诉人参与合同纠纷二审。"
    backend = helpers["make_backend"](body, ["ambiguous"])
    assert run(news(body), backend) == ImportanceValue.NEEDS_REVIEW


def test_same_case_components_without_explicit_total_require_review(helpers):
    body = "甲公司作为原告提起合同纠纷，请求本金600万元、利息400万元。"
    backend = helpers["make_backend"](
        body,
        ["active"],
        [[
            ("600万元", False),
            ("400万元", False),
        ]],
    )
    assert run(news(body, "产业公司", "国有企业"), backend) == ImportanceValue.NEEDS_REVIEW


def test_amount_not_proven_as_target_subject_total_requires_review(helpers):
    body = "甲公司作为原告参与合同纠纷，对方另行主张1000万元。"
    backend = helpers["make_backend"](body, ["active"], [[("1000万元", True)]])
    relation = backend.predicates.amount_relations[0]
    target_total_pair = helpers["pair"](False, body)
    relation.is_explicit_target_claim_total = target_total_pair[0]
    relation.is_not_explicit_target_claim_total = target_total_pair[1]
    assert run(news(body, "产业公司", "国有企业"), backend) == ImportanceValue.NEEDS_REVIEW


def test_different_cases_are_never_summed(helpers):
    body = "甲公司作为原告涉及两起合同纠纷，第一案请求600万元，第二案请求600万元。"
    backend = helpers["make_backend"](
        body,
        ["active", "active"],
        [
            [("600万元", True)],
            [("600万元", True)],
        ],
    )
    assert run(news(body, "产业公司", "国有企业"), backend) == ImportanceValue.LEVEL_2


def test_multiple_cases_take_highest_level(helpers):
    body = "甲公司作为原告请求100万元；另案甲公司作为被告涉及合同纠纷。"
    backend = helpers["make_backend"](
        body,
        ["active", "passive"],
        [[("100万元", True)], []],
    )
    assert run(news(body), backend) == ImportanceValue.LEVEL_3


def test_known_level3_overrides_another_unknown_case(helpers):
    body = "甲公司作为被告涉及合同纠纷；另案仅称甲公司为上诉人。"
    backend = helpers["make_backend"](body, ["passive", "ambiguous"])
    assert run(news(body), backend) == ImportanceValue.LEVEL_3


@pytest.mark.parametrize("amount", ["800万至1200万元", "100万美元", "约1000万元"])
def test_uncertain_amounts_require_review_for_active_party(helpers, amount):
    body = f"甲公司作为原告涉及合同纠纷，诉请金额为{amount}。"
    backend = helpers["make_backend"](
        body, ["active"], [[(amount, True)]]
    )
    assert (
        run(news(body, "产业公司", "国有企业"), backend)
        == ImportanceValue.NEEDS_REVIEW
    )


@pytest.mark.parametrize(
    "amount",
    ["1000万至1200万元", "800万至999万元", "1000万元以上", "低于1000万元"],
)
def test_non_exact_amounts_require_review(helpers, amount):
    body = f"甲公司作为原告涉及合同纠纷，诉请金额为{amount}。"
    backend = helpers["make_backend"](
        body, ["active"], [[(amount, True)]]
    )
    assert (
        run(news(body, "产业公司", "国有企业"), backend)
        == ImportanceValue.NEEDS_REVIEW
    )


def test_explicit_target_total_is_used_without_adding_components(helpers):
    body = "甲公司作为原告涉及合同纠纷，诉请总额1000万元，其中本金1200万元。"
    backend = helpers["make_backend"](
        body,
        ["active"],
        [[
            ("1000万元", True),
            ("1200万元", False),
        ]],
    )
    assert run(news(body, "产业公司", "国有企业"), backend) == ImportanceValue.LEVEL_3


def test_subject_not_direct_party_requires_review(helpers):
    body = "甲公司的子公司乙公司作为被告涉及合同纠纷，甲公司不是案件当事人。"
    backend = helpers["make_backend"](
        body, ["other"], direct_states=[False]
    )
    assert run(news(body), backend) == ImportanceValue.NEEDS_REVIEW


def test_conflicting_complement_predicates_require_review(helpers):
    body = "甲公司作为被告涉及合同纠纷。"
    backend = helpers["make_backend"](body, ["passive"])
    predicate = backend.predicates.cases[0]
    predicate.is_not_direct_party = helpers["value"](TruthValue.TRUE, body)
    assert run(news(body), backend) == ImportanceValue.NEEDS_REVIEW


def test_fabricated_predicate_evidence_is_discarded(helpers):
    body = "甲公司涉及合同纠纷，但角色未披露。"
    backend = helpers["make_backend"](body, ["passive"])
    predicate = backend.predicates.cases[0]
    predicate.is_passive_party = helpers["value"](TruthValue.TRUE, "原文不存在的被告证据")
    predicate.is_not_passive_party = helpers["value"](TruthValue.FALSE, "原文不存在的被告证据")
    result = JudicialLitigationPipeline(backend=backend).run(news(body))
    assert result.final.importance_level == ImportanceValue.NEEDS_REVIEW
    assert result.trace.raw_terms is not None
    assert result.trace.raw_predicates is not None
    assert result.trace.predicates is not None
    assert result.trace.raw_predicates.cases[0].is_passive_party.value == TruthValue.TRUE
    assert result.trace.predicates.cases[0].is_passive_party.value == TruthValue.UNKNOWN
    assert any(
        issue.category.value == "evidence_missing"
        for issue in result.trace.issue_classification
    )


def test_case_display_text_does_not_need_to_be_verbatim_and_format_match_is_logged(helpers):
    body = "甲公司作为被告涉及合同纠纷。"
    backend = helpers["make_backend"](body, ["passive"])
    backend.terms.cases[0].text = "甲公司合同纠纷案件"
    backend.terms.cases[0].evidence_quote = "甲公司 作为 被告涉及合同纠纷。"

    result = JudicialLitigationPipeline(backend=backend).run(news(body))

    assert result.final.importance_level == ImportanceValue.LEVEL_3
    assert any(
        record.item == "case_1.evidence_quote"
        and record.match_mode == EvidenceMatchMode.NORMALIZED
        and record.passed is True
        for record in result.trace.evidence_validation
    )
    assert any(
        record.match_mode == EvidenceMatchMode.EXACT and record.passed is True
        for record in result.trace.evidence_validation
    )


def test_title_cannot_be_used_as_decisive_predicate_evidence(helpers):
    title = "甲公司作为被告涉及合同纠纷"
    body = "甲公司涉及合同纠纷，正文未披露其诉讼角色。"
    sample = NewsInput.model_validate(
        {
            "标题": title,
            "正文": body,
            "主体": "甲公司",
            "事件标签": "司法诉讼",
            "主体类型": "金融机构",
            "股东背景": None,
        }
    )
    backend = helpers["make_backend"](body, ["passive"])
    predicate = backend.predicates.cases[0]
    title_evidence = helpers["value"](TruthValue.TRUE, title).model_copy(
        update={"source": EvidenceSource.TITLE}
    )
    title_counter_evidence = helpers["value"](TruthValue.FALSE, title).model_copy(
        update={"source": EvidenceSource.TITLE}
    )
    predicate.is_passive_party = title_evidence
    predicate.is_not_passive_party = title_counter_evidence

    result = JudicialLitigationPipeline(backend=backend).run(sample)

    assert result.final.importance_level == ImportanceValue.NEEDS_REVIEW
    assert any(
        record.match_mode == EvidenceMatchMode.NON_BODY
        for record in result.trace.evidence_validation
    )


def test_ambiguous_rule_reason_is_classified_separately(helpers):
    body = "甲公司涉及合同纠纷，角色未披露。"
    result = JudicialLitigationPipeline(
        backend=helpers["make_backend"](body, ["unknown"])
    ).run(news(body))

    assert result.final.importance_level == ImportanceValue.NEEDS_REVIEW
    assert any(
        issue.category.value == "rule_ambiguous"
        for issue in result.trace.issue_classification
    )


def test_missing_step1_subject_mention_requires_review(helpers):
    body = "甲公司作为被告涉及合同纠纷。"
    backend = helpers["make_backend"](body, ["passive"])
    backend.terms.subject_mentions = []
    result = JudicialLitigationPipeline(backend=backend).run(news(body))
    assert result.final.importance_level == ImportanceValue.NEEDS_REVIEW
    assert result.trace.technical_error is None


def test_api_failure_is_reported_as_technical_review(helpers):
    body = "甲公司作为被告涉及合同纠纷。"
    result = JudicialLitigationPipeline(backend=helpers["FailingBackend"]()).run(news(body))
    assert result.final.importance_level == ImportanceValue.NEEDS_REVIEW
    assert "技术处理失败" in result.final.reason
    assert result.trace.technical_error is not None
    assert result.trace.issue_classification[0].category.value == "technical_failure"
