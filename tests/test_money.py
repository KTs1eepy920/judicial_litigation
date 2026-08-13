from decimal import Decimal

import pytest

from judicial_litigation.models import AmountStatus
from judicial_litigation.money import parse_amount_text


@pytest.mark.parametrize(
    ("text", "amount_yuan"),
    [
        ("5000万元", Decimal("50000000")),
        ("1亿元", Decimal("100000000")),
        ("三百万元", Decimal("3000000")),
    ],
)
def test_parse_exact_rmb_amounts(text, amount_yuan):
    result = parse_amount_text(text)
    assert result.amount_yuan == amount_yuan
    assert result.status == AmountStatus.EXACT


def test_foreign_currency_without_rmb_equivalent_requires_review():
    result = parse_amount_text("100万美元")
    assert result.status == AmountStatus.FOREIGN
    assert result.amount_yuan is None


def test_foreign_currency_with_rmb_equivalent_uses_equivalent():
    result = parse_amount_text("100万美元（折合人民币700万元）")
    assert result.status == AmountStatus.EXACT
    assert result.amount_yuan == Decimal("7000000")


def test_approximate_amount_is_not_treated_as_exact():
    result = parse_amount_text("约5000万元")
    assert result.status == AmountStatus.APPROXIMATE


@pytest.mark.parametrize("text", ["500万至1000万元", "1000万元以上", "300万元以下"])
def test_non_exact_amounts_are_not_used_for_automatic_judgment(text):
    result = parse_amount_text(text)
    assert result.status == AmountStatus.INVALID
    assert result.amount_yuan is None
