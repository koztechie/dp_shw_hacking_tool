"""Тести класифікатора нагород (етап 20 PLAN_64, факт F8).

Головне правило: **бейдж треку != перемога**. Серед 148 «переможців»
виявилось 66 відзнак за участь (44.6% шуму в цільовій змінній).

Тести використовують ВЛАСНУ тимчасову БД (не спільну `test_db`), бо аудит і
бекфіл мутують рядки — інакше результати одного тесту просочувались б у інші.
"""
import duckdb
import pytest

from src.analyzer.award_classifier import (
    AWARD_TYPES,
    POSITIVE_AWARD_TYPES,
    audit_awards,
    backfill_award_types,
    classify_award,
)
from src.db import MIGRATIONS


@pytest.fixture
def fresh_con():
    """Ізольована БД зі схемою з MIGRATIONS (без розділеного стану)."""
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)")
    for migration in MIGRATIONS:
        con.execute(migration)
    yield con
    con.close()


def _insert(con, pid, track, winner, award=None):
    con.execute(
        """INSERT INTO projects
           (id, hackathon_id, title, description, is_winner, prize_track, award_type)
           VALUES (?, 'h1', 't', 'description', ?, ?, ?)""",
        [pid, winner, track, award],
    )


# ── 1. Правило класифікації ────────────────────────────────────────────


@pytest.mark.parametrize(
    "track, expected",
    [
        # GRAND — загальна (не трекова) номінація хакатону
        ("1st Place Overall", "grand"),
        ("1st Place - Grand", "grand"),
        ("3rd Overall", "grand"),
        ("1st Prize - Grand", "grand"),
        # TRACK — конкурсна перемога: місце або іменована нагорода
        ("1st Place", "track"),
        ("Second Place", "track"),
        ("3rd Prize — Second Runner Up", "track"),
        ("First Place – Frostbyte Champion", "track"),
        ("Best Use of Gemini API", "track"),
        ("Honorable Mention", "track"),
        ("Advanced | Mathematics", "track"),
        ("Advanced | Women-in-Tech", "track"),
        ("Domain Excellence s (10 Categories)", "track"),
        ("People's Choice", "track"),
        ("People's Coice", "track"),          # опечатка на Devpost
        ("Top 10 Best Performers", "track"),
        ("– 1st Place", "track"),
        # PARTICIPATION — відзнака за участь, НЕ перемога
        ("Participation Prize", "participation"),
        ("Participation & Completion Recognition", "participation"),
        ("Participation", "participation"),
        ("Participant", "participation"),
        ("Participation Certificates", "participation"),
        ("Certificate of Highest Distinction", "participation"),
        ("Finalist Certificate + Custom .xyz Domain", "participation"),
        ("Google Swag Kit", "participation"),
        ("Swag Kit", "participation"),
        ("Honorary Participation", "participation"),
        ("Genuine Effort- All in!", "participation"),
        ("Internship Opportunities", "participation"),
        # NONE — не-переможець
        (None, "none"),
        ("", "none"),
        ("   ", "none"),
    ],
)
def test_classify_rule(track, expected):
    assert classify_award(track, is_winner=True) == expected, track


def test_participation_beats_the_word_prize():
    """«Participation Prize» містить «prize», але це НЕ призове місце.

    Саме це значення (21 рядок) було найбільшим джерелом шуму.
    """
    assert classify_award("Participation Prize", True) == "participation"


def test_non_winner_is_none_even_with_a_track():
    """Немає бейджа — немає нагороди, яким би не був текст."""
    assert classify_award("1st Place", False) == "none"
    assert classify_award(None, False) == "none"


def test_unknown_text_is_none_not_track():
    """Невідомий текст НІКОЛИ не стає позитивом: чесний none, не вигадка."""
    for junk in ("lots of money", "???", "free stuff", "TBD", "0", "qwerty"):
        assert classify_award(junk, True) == "none", junk


def test_all_four_values_are_known():
    for track in ("1st Place", "Participation", None, "Advanced | X"):
        assert classify_award(track, True) in AWARD_TYPES


# ── 2. Бекфіл: заповнює тільки NULL, ідемпотентний ──────────────────────


def test_backfill_fills_nulls(fresh_con):
    _insert(fresh_con, "p1", "1st Place", True, None)
    _insert(fresh_con, "p2", "Participation Prize", True, None)
    _insert(fresh_con, "p3", None, False, None)

    assert backfill_award_types(fresh_con) == 3

    got = dict(
        fresh_con.execute("SELECT id, award_type FROM projects ORDER BY id").fetchall()
    )
    assert got == {"p1": "track", "p2": "participation", "p3": "none"}


def test_backfill_is_idempotent_and_skips_filled(fresh_con):
    _insert(fresh_con, "p1", "1st Place", True, None)
    _insert(fresh_con, "p2", "Participation", True, "participation")

    assert backfill_award_types(fresh_con) == 1      # лише p1
    assert backfill_award_types(fresh_con) == 0      # повторно — no-op

    # Заповнене значення не перезаписується навіть якщо правило змінилось
    assert (
        fresh_con.execute("SELECT award_type FROM projects WHERE id='p2'").fetchone()[0]
        == "participation"
    )


def test_backfill_on_empty_db_is_noop(fresh_con):
    assert backfill_award_types(fresh_con) == 0


# ── 3. Аудит: гард етапу 20 ────────────────────────────────────────────


def test_audit_ok_when_everything_is_clean(fresh_con):
    _insert(fresh_con, "p1", "1st Place", True, None)
    _insert(fresh_con, "p2", "Participation", True, None)
    _insert(fresh_con, "p3", None, False, None)
    backfill_award_types(fresh_con)

    audit = audit_awards(fresh_con)
    assert audit["ok"] is True
    assert audit["nulls"] == 0
    assert audit["unknown_values"] == 0
    assert audit["drift"] == 0
    assert audit["total"] == 3
    assert audit["positive"] == 1       # лише track; участь не рахується


def test_audit_detects_missing_label(fresh_con):
    """100% покриття: жоден рядок не може лишитися без award_type."""
    _insert(fresh_con, "p1", "1st Place", True, None)   # не заповнюємо

    audit = audit_awards(fresh_con)
    assert audit["ok"] is False
    assert audit["nulls"] == 1


def test_audit_detects_unknown_value(fresh_con):
    _insert(fresh_con, "p1", None, False, "banana")

    audit = audit_awards(fresh_con)
    assert audit["ok"] is False
    assert audit["unknown_values"] == 1


def test_audit_detects_drift_after_retro_scrape(fresh_con):
    """Гард ретро-скрапінгу: prize_track перезаписали, а мітка застаріла."""
    _insert(fresh_con, "p1", "1st Place", True, "track")

    assert audit_awards(fresh_con)["ok"] is True

    # Імітація ретро-скрапінгу: трек став «Participation Prize», мітка — стара
    fresh_con.execute(
        "UPDATE projects SET prize_track = 'Participation Prize' WHERE id = 'p1'"
    )

    audit = audit_awards(fresh_con)
    assert audit["ok"] is False
    assert audit["drift"] == 1
    assert audit["drift_samples"] and audit["drift_samples"][0][0] == "p1"


# ── 4. Міграції не втрачають колонки під час скидання ───────────────────


def test_reset_training_tables_preserves_migrated_columns(fresh_con):
    """РЕГРЕСІЯ: `CREATE OR REPLACE` відкочував таблиці до стану v0.

    Раніше після скидання навчальних таблиць зникали колонки v3/v4/v5
    (`date_parse_ok`, `prize_amount`, `prize_currency`, `award_type`) —
    втрата даних без застереження. Тепер відновлюються ВСІ міграції.
    """
    from src.db import reset_training_tables

    _insert(fresh_con, "p1", "1st Place", True, "track")
    reset_training_tables(fresh_con)

    def columns(table):
        return {
            r[0]
            for r in fresh_con.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = ?",
                [table],
            ).fetchall()
        }

    assert "award_type" in columns("projects")
    assert {"date_parse_ok", "prize_amount", "prize_currency"} <= columns("hackathons")
    # Скидання прибирає рядки, але не колонки
    assert fresh_con.execute("SELECT COUNT(*) FROM projects").fetchone()[0] == 0


def test_positives_are_grand_or_track():
    """Реальні перемоги — лише grand/track; участь позитивом не є."""
    assert set(POSITIVE_AWARD_TYPES) == {"grand", "track"}
    assert "participation" not in POSITIVE_AWARD_TYPES
