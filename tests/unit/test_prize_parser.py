"""Тести парсера призового фонду (етап 19 PLAN_64, факт F7).

Правило «невідомо ≠ нуль»: `Unknown`/порожнє/незрозуміле -> None,
0 (нуль призів) теж -> None, бо це не «призів немає», а «не знаю».
Жодних конвертацій валют — лише число і валюта окремо.
"""
import pytest

from src.scraper.prize_parser import parse_prize


@pytest.mark.parametrize(
    "raw, expected",
    [
        # Реальні формати зі сторінок Devpost
        ("$10,000", {"amount": 10000, "currency": "USD"}),
        ("$1,000,000 in prizes", {"amount": 1000000, "currency": "USD"}),
        ("€25,000", {"amount": 25000, "currency": "EUR"}),
        ("₴100 000", {"amount": 100000, "currency": "UAH"}),
        ("£1,234", {"amount": 1234, "currency": "GBP"}),
        # Код валюти словом, до або після числа
        ("USD 5,000", {"amount": 5000, "currency": "USD"}),
        ("5000 USD", {"amount": 5000, "currency": "USD"}),
        # Масштаб
        ("1.5M", {"amount": 1500000, "currency": None}),
        ("5k", {"amount": 5000, "currency": None}),
        ("2 000", {"amount": 2000, "currency": None}),
        # Європейський запис десяткового роздільника
        ("10,5", {"amount": 10.5, "currency": None}),
    ],
)
def test_parses_real_world_formats(raw, expected):
    assert parse_prize(raw) == expected, raw


@pytest.mark.parametrize(
    "raw",
    ["Unknown", "", "   ", "TBD", "N/A", "n/a", "none", "not specified", None, 123],
)
def test_unknown_returns_honest_null(raw):
    """Невідоме -> None, а НЕ 0 і не сентинсель 'Unknown'."""
    assert parse_prize(raw) == {"amount": None, "currency": None}, raw


def test_zero_prize_is_null_not_zero():
    """$0.00 — це не «нуль призів», а відсутність сенсу -> None."""
    assert parse_prize("$0.00") == {"amount": None, "currency": None}
    assert parse_prize("0") == {"amount": None, "currency": None}


def test_never_invents_values():
    """Незрозумілий текст ніколи не стає числом."""
    for raw in ("lots of money", "???", "free", "TBA soon"):
        assert parse_prize(raw) == {"amount": None, "currency": None}, raw


def test_amount_is_int_when_integral():
    """Цілі суми зберігаються як int (10000.0 -> 10000)."""
    result = parse_prize("$10,000")
    assert isinstance(result["amount"], int)
    assert result["amount"] == 10000
