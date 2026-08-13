"""主体本人明确诉请总额的解析与人民币归一化。

LLM 只指出“哪一段像金额、它可能属于哪个案件和主体”；本模块只接受正文
明确写出的、属于输入主体本人且属于当前案件的单一人民币诉请总额。金额只能
是确定数值，本金、利息等分项和不同案件金额绝不相加；任何非精确金额和无法
从原文确定人民币数值的外币均转人工确认。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from .models import (
    AmountMention,
    AmountRelation,
    AmountStatus,
    NormalizedAmountTrace,
    TruthValue,
)


_FOREIGN_CURRENCIES = re.compile(
    r"美元|港元|欧元|日元|英镑|澳元|加元|新加坡元|韩元|卢布"
)
_NUMBER = r"[0-9][0-9,]*(?:\.[0-9]+)?|[零〇一二两三四五六七八九十百千万亿点]+"
_UNIT = r"亿元|万元|亿|万|元"
_NON_EXACT_AMOUNT = re.compile(
    rf"(?:{_NUMBER})(?:{_UNIT})?(?:至|到|[-—~～])(?:{_NUMBER})(?:{_UNIT})|"
    r"超过|超出|大于|逾|至少|不低于|不少于|以上|少于|低于|小于|至多|不高于|不超过|以下"
)
_APPROXIMATE_AMOUNT = re.compile(r"约|大约|近|左右")


@dataclass(frozen=True)
class ParsedAmount:
    """一段金额原文的确定性解析结果；只有 ``EXACT`` 允许进入 Z3。"""

    amount_yuan: Decimal | None
    status: AmountStatus


@dataclass(frozen=True)
class CaseAmountResult:
    """一个案件的可用精确金额、每笔解析轨迹和未解决问题。"""

    amount_yuan: Decimal | None
    traces: list[NormalizedAmountTrace]
    issues: list[str]


def parse_amount_text(text: str) -> ParsedAmount:
    """解析一段金额原文，只接受明确的单一人民币数值。

    不查询外部汇率。外币只有在同一原文明确给出精确人民币等值时才可使用；
    非精确金额不会转换成不等式约束，而是保留为不可自动判定。
    """

    normalized = "".join(
        character
        for character in unicodedata.normalize("NFKC", text)
        if not character.isspace()
    )
    if not normalized:
        return ParsedAmount(None, AmountStatus.INVALID)

    if _FOREIGN_CURRENCIES.search(normalized):
        rmb_match = re.search(
            rf"(?:折合|约合)?人民币(?:约)?(?P<number>{_NUMBER})(?P<unit>{_UNIT})",
            normalized,
        )
        if rmb_match is None:
            rmb_match = re.search(
                rf"(?:折合|约合)?(?:约)?(?P<number>{_NUMBER})(?P<unit>亿元|万元|元)人民币",
                normalized,
            )
        if rmb_match is None:
            return ParsedAmount(None, AmountStatus.FOREIGN)
        if _APPROXIMATE_AMOUNT.search(rmb_match.group(0)):
            return ParsedAmount(None, AmountStatus.APPROXIMATE)
        value = _to_yuan(rmb_match.group("number"), rmb_match.group("unit"))
        return (
            ParsedAmount(value, AmountStatus.EXACT)
            if value is not None
            else ParsedAmount(None, AmountStatus.INVALID)
        )

    if _APPROXIMATE_AMOUNT.search(normalized):
        return ParsedAmount(None, AmountStatus.APPROXIMATE)
    if _NON_EXACT_AMOUNT.search(normalized):
        return ParsedAmount(None, AmountStatus.INVALID)

    match = re.search(rf"(?P<number>{_NUMBER})(?P<unit>{_UNIT})", normalized)
    if match is None:
        return ParsedAmount(None, AmountStatus.INVALID)
    value = _to_yuan(match.group("number"), match.group("unit"))
    return (
        ParsedAmount(value, AmountStatus.EXACT)
        if value is not None
        else ParsedAmount(None, AmountStatus.INVALID)
    )


def normalize_case_amount(
    case_id: str,
    amounts: list[AmountMention],
    relations: list[AmountRelation],
) -> CaseAmountResult:
    """取得一个案件可用于门槛判断的唯一明确人民币诉请总额。"""

    amount_by_id = {item.amount_id: item for item in amounts}
    traces: list[NormalizedAmountTrace] = []
    issues: list[str] = []
    usable: list[tuple[AmountMention, ParsedAmount]] = []

    for relation in relations:
        if relation.case_id != case_id or not _relation_is_true(relation):
            continue
        mention = amount_by_id.get(relation.amount_id)
        if mention is None:
            issues.append(f"{relation.amount_id}: 找不到对应金额术语")
            continue
        parsed = parse_amount_text(mention.text)
        trace = _make_trace(mention, parsed)
        traces.append(trace)
        if parsed.status != AmountStatus.EXACT or parsed.amount_yuan is None:
            issues.append(f"{mention.amount_id}: {trace.explanation}")
            continue
        usable.append((mention, parsed))

    unique_totals = {mention.amount_id: parsed for mention, parsed in usable}
    if not unique_totals:
        if not issues:
            issues.append("没有正文明确写出的、属于输入主体本人诉请的案件总金额")
        return CaseAmountResult(None, traces, issues)

    distinct = {parsed.amount_yuan for parsed in unique_totals.values()}
    if len(distinct) > 1:
        issues.append("同一案件出现相互冲突的主体本人明确诉请总额")
        return CaseAmountResult(None, traces, issues)
    return CaseAmountResult(next(iter(distinct)), traces, issues)


def _relation_is_true(relation: AmountRelation) -> bool:
    """判断金额是否可作为主体本人在当前案件的明确诉请总额。"""

    belongs = relation.amount_belongs_to_case.value
    not_belongs = relation.amount_does_not_belong_to_case.value
    target_total = relation.is_explicit_target_claim_total.value
    not_target_total = relation.is_not_explicit_target_claim_total.value
    return (
        belongs == TruthValue.TRUE
        and not_belongs != TruthValue.TRUE
        and target_total == TruthValue.TRUE
        and not_target_total != TruthValue.TRUE
    )


def _make_trace(
    mention: AmountMention,
    parsed: ParsedAmount,
) -> NormalizedAmountTrace:
    """把金额解析结果转换成可写入调试 JSON 的记录。"""

    explanations = {
        AmountStatus.EXACT: "已换算为确定的人民币金额",
        AmountStatus.APPROXIMATE: "金额带有约数表达，不能自动进行精确门槛判断",
        AmountStatus.FOREIGN: "只有外币金额，原文没有明确的人民币等值金额",
        AmountStatus.INVALID: "金额不是可用于判定的明确单一人民币总额",
        AmountStatus.MISSING: "没有金额",
    }
    return NormalizedAmountTrace(
        amount_id=mention.amount_id,
        original_text=mention.text,
        status=parsed.status,
        amount_yuan=_decimal_text(parsed.amount_yuan),
        explanation=explanations[parsed.status],
    )


def _to_yuan(number_text: str, unit: str) -> Decimal | None:
    """把阿拉伯或中文数字乘以元、万、亿单位，统一为人民币元。"""

    try:
        if re.fullmatch(r"[0-9][0-9,]*(?:\.[0-9]+)?", number_text):
            number = Decimal(number_text.replace(",", ""))
        else:
            number = _chinese_to_decimal(number_text)
        multipliers = {
            "元": Decimal("1"),
            "万": Decimal("10000"),
            "万元": Decimal("10000"),
            "亿": Decimal("100000000"),
            "亿元": Decimal("100000000"),
        }
        return number * multipliers[unit]
    except (InvalidOperation, KeyError, ValueError):
        return None


def _chinese_to_decimal(text: str) -> Decimal:
    """把中文数字（含“小数点”）转为 ``Decimal``，避免浮点精度误差。"""

    digits = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if "点" in text:
        integer_text, fractional_text = text.split("点", 1)
        integer = _chinese_integer(integer_text, digits) if integer_text else 0
        fractional = "".join(str(digits[char]) for char in fractional_text)
        return Decimal(f"{integer}.{fractional}")
    return Decimal(_chinese_integer(text, digits))


def _chinese_integer(text: str, digits: dict[str, int]) -> int:
    """解析中文整数的十、百、千、万、亿层级。"""

    if all(char in digits for char in text):
        return int("".join(str(digits[char]) for char in text))
    unit_values = {"十": 10, "百": 100, "千": 1000, "万": 10000, "亿": 100000000}
    total = 0
    section = 0
    number = 0
    for char in text:
        if char in digits:
            number = digits[char]
            continue
        unit = unit_values.get(char)
        if unit is None:
            raise ValueError("无法识别的中文数字")
        if unit < 10000:
            section += (number or 1) * unit
        else:
            section += number
            total = (total + section) * unit
            section = 0
        number = 0
    return total + section + number


def _decimal_text(value: Decimal | None) -> str | None:
    """把 ``Decimal`` 安全序列化为 JSON 友好的普通字符串。"""

    if value is None:
        return None
    return format(value.normalize(), "f")
