"""Тести парсера періоду подачі (етап 12 PLAN_64, факт F6).

До виправлення `orchestrator` різав рядок `[:10]`/`[-10:]`, і в базу
потрапляло `start_date='Apr 05 - 0'`, `end_date='- 06, 2024'` — перевірено
на реальних 87 рядках. Тут фіксуємо правильну поведінку: ISO або чесний None.
"""
import pytest

from src.scraper.period_parser import parse_submission_period


@pytest.mark.parametrize(
    "raw,expected",
    [
        # Реальні значення з data/dp_shw.duckdb (до виправлення вони були зламані)
        ("Apr 05 - Jun 06, 2024", ("2024-04-05", "2024-06-06")),
        ("Jul 13 - Aug 21, 2026", ("2026-07-13", "2026-08-21")),
        ("May 27 - May 29, 2026", ("2026-05-27", "2026-05-29")),
        ("Apr 15 - Jul 15, 2026", ("2026-04-15", "2026-07-15")),
        ("Jun 09 - Jul 05, 2026", ("2026-06-09", "2026-07-05")),
        # Перехід року
        ("Dec 20 - Jan 05, 2025", ("2024-12-20", "2025-01-05")),
        # ISO-діапазон (така фікстура в tests/unit/test_scraper.py)
        ("2026-07-10 to 2026-07-11", ("2026-07-10", "2026-07-11")),
        ("2026-07-10 – 2026-07-11", ("2026-07-10", "2026-07-11")),
        # Одна дата
        ("Jan 15, 2024", ("2024-01-15", "2024-01-15")),
        ("2026-07-10", ("2026-07-10", "2026-07-10")),
    ],
)
def test_parses_known_formats(raw, expected):
    assert parse_submission_period(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",                       # порожній рядок
        None,                     # відсутнє поле
        "Apr 05 - 0",             # САМЕ той формат, що був у базі (зріз [:10])
        "- 06, 2024",             # друга половина зламаного зрізу
        "Ongoing",                # Devpost віддає так для активних
        "TBD",
        "not a date at all",
        "Apr 31 - May 01, 2026",  # 31 квітня не існує
        "13 month - 14 month, 2026",
    ],
)
def test_unknown_or_broken_input_returns_honest_null(raw):
    """Жодних частин вихідного рядка: тільки ISO або None."""
    start, end = parse_submission_period(raw)
    assert start is None and end is None, f"очікував (None, None), отримано {(start, end)}"
    if start is not None:
        assert len(start) == 10 and start[4] == "-" and start[7] == "-"


def test_never_returns_sliced_junk():
    """Головний інваріант етапу: результат ніколи не містить ' - ' або хвоста рядка."""
    for raw in ("Apr 05 - Jun 06, 2024", "Apr 05 - 0", "- 06, 2024", "Jul 13 - Aug 21, 2026"):
        start, end = parse_submission_period(raw)
        for value in (start, end):
            if value is not None:
                assert " - " not in value
                assert not value.startswith("- ")
                assert len(value) == 10


def test_start_not_after_end_for_normal_range():
    start, end = parse_submission_period("Apr 05 - Jun 06, 2024")
    assert start <= end


def test_whitespace_is_normalised():
    assert parse_submission_period("  Apr   05  -  Jun  06,  2024  ") == (
        "2024-04-05",
        "2024-06-06",
    )


# ── Прапорець якості `ok` (етап 18 PLAN_64) ────────────────────────────
# `ok=False` ЛИШЕ коли рядок дат був, але ми його не зрозуміли.
# "Ongoing" / порожнє поле -> ok=True: дат немає, але це не наш дефект.

from src.scraper.period_parser import parse_submission_period_detailed as detailed


def test_detailed_ok_true_for_recognised_formats():
    assert detailed("Apr 05 - Jun 06, 2024") == {
        "start": "2024-04-05", "end": "2024-06-06", "ok": True,
    }
    assert detailed("2026-07-10 to 2026-07-11")["ok"] is True
    assert detailed("Jan 15, 2024") == {"start": "2024-01-15", "end": "2024-01-15", "ok": True}
    assert detailed("Dec 20 - Jan 05, 2025") == {
        "start": "2024-12-20", "end": "2025-01-05", "ok": True,
    }


def test_detailed_ok_true_when_no_dates_in_source():
    """Формат без дат (Ongoing) і порожнє поле — НЕ наш дефект."""
    for raw in ("Ongoing", "ONGOING", "  ongoing  ", "", None, "   "):
        result = detailed(raw)
        assert result == {"start": None, "end": None, "ok": True}, (raw, result)


def test_detailed_ok_false_when_string_not_understood():
    """Сміття від зрізу, невідомий формат, невалідна дата -> ok=False."""
    for raw in (
        "Apr 05 - 0",           # різання [:10] (F6)
        "- 06, 2024",           # різання [-10:] (F6)
        "TBD",
        "not a date",
        "Apr 31 - May 01, 2026",   # 31 квітня не існує
        "13 month - 14 month, 2026",
    ):
        result = detailed(raw)
        assert result["ok"] is False, (raw, result)
        assert result["start"] is None and result["end"] is None, (raw, result)


def test_detailed_never_returns_junk_fragments():
    """Головний інваріант: жодне значення не містить частин вихідного рядка."""
    for raw in ("Apr 05 - 0", "- 06, 2024", "Apr 05 - Jun 06, 2024", "Ongoing"):
        result = detailed(raw)
        for value in (result["start"], result["end"]):
            if value is not None:
                assert " - " not in value
                assert not value.startswith("-")
                assert len(value) == 10


def test_wrapper_matches_detailed():
    """Сумісна обгортка повертає ті самі дати, що й detailed."""
    for raw in ("Apr 05 - Jun 06, 2024", "Ongoing", "Apr 05 - 0", None):
        assert parse_submission_period(raw) == (
            detailed(raw)["start"], detailed(raw)["end"]
        )


# ── iso_date: структурована ISO-дата, а НЕ зріз рядка (етап 23) ────────
# Урок F6: `[:10]` на відрізаному рядку давав 'Apr 05 - 0' як «дату».

from src.scraper.period_parser import iso_date


def test_iso_date_accepts_real_iso():
    assert iso_date("2026-05-21T05:00:00.000-04:00") == "2026-05-21"
    assert iso_date("2026-05-21T00:00:00Z") == "2026-05-21"
    assert iso_date("2026-05-21") == "2026-05-21"
    assert iso_date("  2026-12-01  ") == "2026-12-01"


def test_iso_date_rejects_garbage_and_slices():
    """Ніколи не приймати частину рядка — це і є захист від F6."""
    for bad in (
        "Apr 05 - 0",              # урожай F6
        "May 21 - 2 to - 26, 2026",
        "2026052100",              # без роздільників
        "2026-05-21T05",           # обірваний час
        "2026-05-21 junk",         # зайве після дати
        "2026-13-01",              # неіснуючий місяць
        "2026-02-31",              # неіснуючий день
        "", None, 123, "  ",
    ):
        assert iso_date(bad) is None, bad
