"""Тести інкрементального скрейпу до цілі (етап 25 PLAN_64).

Тут — логіка, яку можна перевірити БЕЗ мережі й без скрейпу:
  * парсер `robots.txt` (повага до ToS — не декларація, а правило);
  * парс призового фонду з HTML, який віддає API (без нього пріоритет
    «великі призи спершу» був декорацією);
  * узгодженість цілі в `config/data_target.py` зі звітом `docs/DATA_TARGET.md`.
"""
import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "saturate_data.py"
SPEC = importlib.util.spec_from_file_location("saturate_data", _SCRIPT)
sat = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sat)


# ── robots.txt: повага до ToS як правило, а не гасло ───────────────────


def test_robots_empty_disallow_allows_everything():
    """Так виглядає `devpost.com/robots.txt` для `User-agent: *`."""
    ok, why = sat.robots_allows("User-agent: *\nDisallow:\n", "DP-SHW-Hacking-Tool/1.0")
    assert ok is True
    assert "дозволено" in why


def test_robots_root_disallow_blocks():
    ok, why = sat.robots_allows("User-agent: *\nDisallow: /\n", "DP-SHW-Hacking-Tool/1.0")
    assert ok is False
    assert "/" in why


def test_robots_falls_back_to_wildcard_block():
    """Нашого агента немає в списку -> діє блок `*` (RFC 9309)."""
    body = ("User-agent: BLEXBot\nDisallow: /\n\n"
            "User-agent: *\nDisallow:\n")
    ok, _ = sat.robots_allows(body, "DP-SHW-Hacking-Tool/1.0")
    assert ok is True


def test_robots_respects_block_for_our_agent():
    body = ("User-agent: DP-SHW-Hacking-Tool\nDisallow: /\n\n"
            "User-agent: *\nDisallow:\n")
    ok, why = sat.robots_allows(body, "DP-SHW-Hacking-Tool/1.0")
    assert ok is False, "специфічна заборона для нашого агента має діяти"
    # агент у поясненні — у нижньому регістрі (порівняння теж нижнім)
    assert "dp-shw-hacking-tool" in why.lower()


def test_robots_specific_subpath_does_not_block_our_urls():
    """Часткова заборона (`/private/`) не зачіпає наші шляхи на субдоменах."""
    body = "User-agent: *\nDisallow: /private/\n"
    ok, why = sat.robots_allows(body, "DP-SHW-Hacking-Tool/1.0")
    assert ok is True
    assert "private" in why


def test_robots_missing_file_is_not_a_block():
    ok, why = sat.robots_allows("", "DP-SHW-Hacking-Tool/1.0")
    assert ok is True
    assert "немає блоку" in why


# ── Призовий фонд: API віддає HTML, а не число ──────────────────────────


@pytest.mark.parametrize("raw, expected", [
    ("$<span data-currency-value>67,500</span>", 67500.0),
    ("$<span data-currency-value>50</span>", 50.0),
    ("₹ <span data-currency-value>2,874,792</span>", 2874792.0),
    ("£1,000", 1000.0),
    (None, 0.0),
    ("", 0.0),
    ("немає числа", 0.0),
])
def test_prize_amount_parses_html(raw, expected):
    """Раніше `float(html)` кидав виняток -> `0.0` для ВСІХ, і сортування
    за призом було декорацією, а не правилом."""
    assert sat.prize_amount({"prize_amount": raw}) == expected


def test_prize_amount_sorts_by_size():
    hackathons = [
        {"title": "small", "prize_amount": "$<span data-currency-value>50</span>"},
        {"title": "huge", "prize_amount": "$<span data-currency-value>6,414,322</span>"},
        {"title": "mid", "prize_amount": "$<span data-currency-value>67,500</span>"},
        {"title": "none", "prize_amount": None},
    ]
    hackathons.sort(key=sat.prize_amount, reverse=True)
    assert [h["title"] for h in hackathons] == ["huge", "mid", "small", "none"]


def test_prize_label_does_not_leak_html():
    assert sat.prize_label({"prize_amount": "$<span data-currency-value>67,500</span>"}) == "$67,500"
    assert sat.prize_label({"prize_amount": None}) == "—"
    assert "<span" not in sat.prize_label({"prize_amount": "£1,000"})


# ── Ціль: щоб config і звіт не розійшлися ───────────────────────────────


def test_target_is_above_baseline():
    from config.data_target import BASELINE_PROJECTS, TARGET_PROJECTS

    assert TARGET_PROJECTS > BASELINE_PROJECTS, (
        "ціль має бути вище поточного стану — інакше збирати нічого"
    )


def test_target_agrees_with_the_report():
    """`config/data_target.py` і `docs/DATA_TARGET.md` — одне число.

    Один з них можна змінити вручну, забувши інший — тоді лічильник
    у `/training/status` і обґрунтування в звіті говорили б різне.
    """
    from config.data_target import TARGET_PROJECTS

    report = Path(__file__).resolve().parents[2] / "docs" / "DATA_TARGET.md"
    assert report.exists(), "звіт обґрунтування цілі відсутній"
    text = report.read_text(encoding="utf-8")
    assert str(TARGET_PROJECTS) in text, (
        f"ціль {TARGET_PROJECTS} не згадана в {report.name} — числа розійшлись"
    )
    assert "sqrt" in text or "√" in text, "у звіті має бути метод екстраполяції"
