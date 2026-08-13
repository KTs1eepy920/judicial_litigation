"""使用 Z3 证明单个案件的重要性等级。

本模块不读取新闻原文，也不调用 LLM。它只接收已经完成证据校验、角色归纳和
金额归一化的 ``CaseFacts``，然后检查等级 3 或等级 2 是否被全部可能情况唯一
证明。无法证明唯一等级时返回“需人工确认”，不会让求解器任意选择一个答案。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP

from z3 import And, Bool, BoolVal, Int, Not, Or, Solver, unsat

from .models import (
    ImportanceValue,
    NormalizedRole,
    ShareholderBackground,
    SubjectType,
)


# 门槛统一使用“人民币元”；写成 Decimal 是为了避免 0.1 一类浮点误差。
FINANCIAL_THRESHOLD = Decimal("50000000")
STATE_INDUSTRIAL_THRESHOLD = Decimal("10000000")
PRIVATE_INDUSTRIAL_THRESHOLD = Decimal("3000000")


@dataclass(frozen=True)
class CaseFacts:
    """送入 Z3 前一个案件的已核验业务事实。

    ``missing_or_conflicting_facts`` 不直接作为 Z3 公式的一部分，但会在无法
    唯一证明等级时回传给人工复核。
    """

    case_id: str
    role: NormalizedRole
    subject_type: SubjectType | None
    shareholder_background: ShareholderBackground | None
    amount_yuan: Decimal | None
    missing_or_conflicting_facts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class LogicDecision:
    """Z3 对一个案件给出的等级、命中规则及可解释事实。"""

    level: ImportanceValue
    rule_id: str
    explanation: str
    z3_facts: list[str]
    missing_or_conflicting_facts: list[str]


def evaluate_case(facts: CaseFacts) -> LogicDecision:
    """证明单个案件应为等级 3、等级 2，还是需人工确认。

    参数：``facts`` 是已从原文证据、谓词和金额模块汇总的案件事实。
    返回：``LogicDecision``，其中 ``z3_facts`` 可用于检查求解器实际使用了什么。
    依赖：Z3 SMT Solver。
    核心规则：被动角色直接命中 R3-1；主动角色需同时满足主体属性、完整金额和
    对应门槛；完整但未命中 R3 才能证明 R2-1。
    限制：主体属性或明确人民币诉请总额缺失时，公式不会唯一成立，必须人工确认。
    """

    # 为当前 case_id 创建独立逻辑变量，确保多案件之间绝不会共享角色或金额事实。
    solver = Solver()
    direct = Bool(f"{facts.case_id}_direct")
    passive = Bool(f"{facts.case_id}_passive")
    active = Bool(f"{facts.case_id}_active")
    other = Bool(f"{facts.case_id}_other")
    financial = Bool(f"{facts.case_id}_financial")
    industrial = Bool(f"{facts.case_id}_industrial")
    state_owned = Bool(f"{facts.case_id}_state_owned")
    private_owned = Bool(f"{facts.case_id}_private_owned")
    amount_known = Bool(f"{facts.case_id}_amount_known")
    amount_fen = Int(f"{facts.case_id}_amount_fen")
    complete = Bool(f"{facts.case_id}_facts_complete")
    level3 = Bool(f"{facts.case_id}_level3")
    level2 = Bool(f"{facts.case_id}_level2")

    # 基础一致性约束：金额不能为负；主体类型和股东背景在同一维度不能同时为两类。
    solver.add(amount_fen >= 0)
    solver.add(Or(financial, industrial), Not(And(financial, industrial)))
    solver.add(Or(state_owned, private_owned), Not(And(state_owned, private_owned)))

    # 同时写入机器可计算约束和人可阅读的 z3_facts，便于调试时核对二者一致。
    z3_facts: list[str] = []
    _bind_role(solver, facts.role, direct, passive, active, other, z3_facts)
    _bind_subject_type(solver, facts.subject_type, financial, industrial, z3_facts)
    _bind_ownership(
        solver,
        facts.shareholder_background,
        state_owned,
        private_owned,
        z3_facts,
    )

    # 金额已知时写入精确等式；当前不接受非精确金额参与自动判定。
    if facts.amount_yuan is None:
        solver.add(amount_known == BoolVal(False))
        z3_facts.append("amount_known = false")
    else:
        solver.add(amount_known == BoolVal(True))
        amount_fen_value = _yuan_to_fen(facts.amount_yuan)
        solver.add(amount_fen == amount_fen_value)
        z3_facts.append("amount_known = true")
        z3_facts.append(f"amount = {facts.amount_yuan}元")

    # “事实完整”是主动角色规则的硬门槛，不能因金额很大就绕过缺失主体属性。
    facts_complete = _facts_are_complete(facts)
    solver.add(complete == BoolVal(facts_complete))
    z3_facts.append(f"facts_complete = {str(facts_complete).lower()}")

    # R3-1：直接被动方不需要金额即可判为 3。
    passive_rule = And(direct, passive)
    # R3-2 至 R3-4：主动方必须是完整事实，且金额达到其唯一适用门槛。
    financial_rule = And(
        complete,
        direct,
        active,
        financial,
        amount_known,
        amount_fen >= _yuan_to_fen(FINANCIAL_THRESHOLD),
    )
    state_rule = And(
        complete,
        direct,
        active,
        industrial,
        state_owned,
        amount_known,
        amount_fen >= _yuan_to_fen(STATE_INDUSTRIAL_THRESHOLD),
    )
    private_rule = And(
        complete,
        direct,
        active,
        industrial,
        private_owned,
        amount_known,
        amount_fen >= _yuan_to_fen(PRIVATE_INDUSTRIAL_THRESHOLD),
    )
    # level2 不是“默认值”：只有完整且未命中任何 R3 规则时才成立。
    solver.add(level3 == Or(passive_rule, financial_rule, state_rule, private_rule))
    solver.add(level2 == And(complete, Not(level3)))

    # 先确认已知事实本身没有矛盾；矛盾时不再试图给出业务等级。
    if solver.check() == unsat:
        return LogicDecision(
            level=ImportanceValue.NEEDS_REVIEW,
            rule_id="REVIEW",
            explanation="案件事实彼此矛盾，Z3无法建立一致模型",
            z3_facts=z3_facts,
            missing_or_conflicting_facts=facts.missing_or_conflicting_facts,
        )

    # “蕴含”表示所有满足当前事实的可能世界都为该等级，而不是存在某一种可能。
    level3_entailed = _is_entailed(solver, level3)
    level2_entailed = _is_entailed(solver, level2)
    if level3_entailed and level2_entailed:
        return LogicDecision(
            level=ImportanceValue.NEEDS_REVIEW,
            rule_id="REVIEW",
            explanation="等级2和等级3同时成立，规则结果冲突",
            z3_facts=z3_facts,
            missing_or_conflicting_facts=facts.missing_or_conflicting_facts,
        )
    if level3_entailed:
        rule_id, explanation = _level3_reason(facts)
        return LogicDecision(
            level=ImportanceValue.LEVEL_3,
            rule_id=rule_id,
            explanation=explanation,
            z3_facts=z3_facts,
            missing_or_conflicting_facts=[],
        )
    if level2_entailed:
        return LogicDecision(
            level=ImportanceValue.LEVEL_2,
            rule_id="R2-1",
            explanation=_level2_reason(facts),
            z3_facts=z3_facts,
            missing_or_conflicting_facts=[],
        )
    missing = facts.missing_or_conflicting_facts or ["现有事实不能唯一证明等级2或等级3"]
    return LogicDecision(
        level=ImportanceValue.NEEDS_REVIEW,
        rule_id="REVIEW",
        explanation="判断所需事实缺失、冲突或跨越规则门槛",
        z3_facts=z3_facts,
        missing_or_conflicting_facts=missing,
    )


def _bind_role(solver, role, direct, passive, active, other, facts: list[str]) -> None:
    """把已归纳的角色状态写成 Z3 布尔事实，并同步记录可读轨迹。

    ``BOTH`` 保留同案同时主动、被动的事实；规则层会因被动方成立而优先命中
    R3-1。``UNKNOWN`` 不强行补值，使 Z3 正确返回无法唯一证明。
    """

    mapping = {
        NormalizedRole.BOTH: (True, True, True, False),
        NormalizedRole.PASSIVE: (True, True, False, False),
        NormalizedRole.ACTIVE: (True, False, True, False),
        NormalizedRole.OTHER: (True, False, False, True),
    }
    values = mapping.get(role)
    if values is None:
        facts.append("role = unknown")
        return
    names = ("direct", "passive", "active", "other")
    # 四个布尔变量一起绑定，避免只绑定“被动”而遗留其他角色为任意值。
    for variable, name, value in zip(
        (direct, passive, active, other), names, values, strict=True
    ):
        solver.add(variable == BoolVal(value))
        facts.append(f"{name} = {str(value).lower()}")


def _bind_subject_type(solver, subject_type, financial, industrial, facts: list[str]) -> None:
    """把输入提供的主体类型写入 Z3；缺失时保留 unknown，不让程序猜测。"""

    if subject_type == SubjectType.FINANCIAL:
        solver.add(financial, Not(industrial))
        facts.append("subject_type = 金融机构")
    elif subject_type == SubjectType.INDUSTRIAL:
        solver.add(industrial, Not(financial))
        facts.append("subject_type = 产业公司")
    else:
        facts.append("subject_type = unknown")


def _bind_ownership(
    solver,
    background,
    state_owned,
    private_owned,
    facts: list[str],
) -> None:
    """把产业公司股东背景写入 Z3；金融机构未提供背景不影响其规则。"""

    if background == ShareholderBackground.STATE_OWNED:
        solver.add(state_owned, Not(private_owned))
        facts.append("shareholder_background = 国有企业")
    elif background == ShareholderBackground.PRIVATE:
        solver.add(private_owned, Not(state_owned))
        facts.append("shareholder_background = 民营企业")
    else:
        facts.append("shareholder_background = unknown")


def _facts_are_complete(facts: CaseFacts) -> bool:
    """判断案件是否具备自动判定等级 2 的必要事实。

    被动方和其他明确角色不依赖金额即可完整；主动方则必须有“主体本人明确
    诉请总额”，并且金融机构要有主体类型、产业公司还要有股东背景。非直接
    当事人已经在流水线阶段转人工确认，不会进入此函数的完整事实分支。
    """

    if facts.role in {
        NormalizedRole.BOTH,
        NormalizedRole.PASSIVE,
        NormalizedRole.OTHER,
    }:
        return True
    if facts.role != NormalizedRole.ACTIVE or facts.amount_yuan is None:
        return False
    if facts.subject_type == SubjectType.FINANCIAL:
        return True
    if facts.subject_type == SubjectType.INDUSTRIAL:
        return facts.shareholder_background in {
            ShareholderBackground.STATE_OWNED,
            ShareholderBackground.PRIVATE,
        }
    return False


def _is_entailed(solver: Solver, expression) -> bool:
    """验证某个表达式是否被当前事实必然推出。

    方法：临时加入 ``Not(expression)``。若此时无解，说明反例不存在，原表达式
    才是真正被证明；若仍有解，则存在反例，不能自动采用该等级。
    """

    solver.push()
    solver.add(Not(expression))
    result = solver.check() == unsat
    solver.pop()
    return result


def _level3_reason(facts: CaseFacts) -> tuple[str, str]:
    """把已证明的等级 3 回译为命中规则编号和业务语言理由。"""

    if facts.role in {NormalizedRole.BOTH, NormalizedRole.PASSIVE}:
        return "R3-1", "主体在案件中属于被动角色"
    if facts.subject_type == SubjectType.FINANCIAL:
        return "R3-2", "主体属于金融机构、在案件中是主动角色，诉请金额达到5000万元"
    if facts.shareholder_background == ShareholderBackground.STATE_OWNED:
        return "R3-3", "主体属于国有产业公司、在案件中是主动角色，诉请金额达到1000万元"
    return "R3-4", "主体属于民营产业公司、在案件中是主动角色，诉请金额达到300万元"


def _level2_reason(facts: CaseFacts) -> str:
    """把已证明的等级 2 按角色补充为更易读的业务解释。"""

    if facts.role == NormalizedRole.OTHER:
        return "主体是第三人、案外人等其他明确角色，没有命中等级3规则"
    if facts.role == NormalizedRole.ACTIVE:
        return "主体是主动角色，但该案件诉请金额未达到对应等级3门槛"
    return "案件事实完整，但没有命中任何等级3规则"


def _yuan_to_fen(value: Decimal) -> int:
    """把元转为分对应的整数，供 Z3 ``Int`` 比较，避免小数精度问题。"""

    return int((value * Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
