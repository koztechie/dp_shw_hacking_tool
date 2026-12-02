"""Якість даних ЯК ТЕСТ (етап 26 PLAN_64).

Тут перевіряється не «чи гарно виглядають числа», а **чи перевірки взагалі
працюють**: кожен тест свідомо ламає один аспект даних і чекає, що
відповідна перевірка це помітить. Це і є feedback loop: коли парсер знову
зламається і почне писати сміття, тут з'являється НОВИЙ тест на цей
конкретний спосіб зламу.

Приймання етапа — «тест падає, якщо навмисно вставити рядок `Apr 05 - 0`»:
див. `test_rejects_sliced_date_row`. Той самий набір перевірок працює
після кожного скрейпу і пише `data/reports/data_quality.json`
(див. `src/utils/data_quality.py::run_and_write_report`).
"""
from pathlib import Path

import duckdb
import pytest

from src.db import MIGRATIONS
from src.utils.data_quality import (
    AWARD_TYPES,
    POSITIVES_MAX_RATE,
    POSITIVES_MIN_RATE,
    check_data_quality,
)

PROD_DB = Path(__file__).resolve().parents[2] / "data" / "dp_shw.duckdb"


@pytest.fixture
def con():
    """Чиста БД зі схемою проєкту і мінімальним, але ВАЛІДНИМ набором даних."""
    c = duckdb.connect(":memory:")
    c.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)")
    for migration in MIGRATIONS:
        c.execute(migration)
    _seed(c)
    yield c
    c.close()


def _seed(c, n_projects: int = 4, positives: int = 1):
    """`n_projects` проєктів, з них `positives` — реальні перемоги (25%)."""
    c.execute(
        """INSERT INTO hackathons
           (id, url, title, start_date, end_date, date_parse_ok,
            prize_total, prize_amount, prize_currency, participant_count)
           VALUES ('h1', 'https://x.devpost.com/', 'Hack',
                   '2026-05-21', '2026-05-26', TRUE,
                   '$ 100,000 in prizes', 100000, 'USD', 42)"""
    )
    for i in range(n_projects):
        positive = i < positives
        c.execute(
            """INSERT INTO projects
               (id, hackathon_id, title, description, is_winner, project_url, award_type)
               VALUES (?, 'h1', ?, 'Достатньо довгий опис', ?, ?, ?)""",
            [f"p{i}", f"Проєкт {i}", positive,
             f"https://devpost.com/software/p{i}",
             "grand" if positive else "none"],
        )
        c.execute(
            """INSERT INTO features
               (project_id, uses_sponsor_tech, tech_count, has_social_angle,
                description_length, novelty_score, has_github, readme_length,
                commit_count_48h, sponsor_challenge_match, has_video_demo,
                competition_density, prize_numeric, semantic_pca_1,
                semantic_pca_2, semantic_pca_3, github_stars,
                github_metrics_available)
               VALUES (?, FALSE, 1, FALSE, 40, 0.5, TRUE, NULL, NULL,
                       FALSE, FALSE, 1.0, 1000, 0.1, 0.2, 0.3, NULL, FALSE)""",
            [f"p{i}"],
        )


def _failed(result) -> set:
    return set(result["failed"])


def _assert_fails_on(con, *, row_sql=None, row_params=(), check_name: str):
    """Вставляє рядок-порушник і чекає, що САМЕ ця перевірка захворіє."""
    baseline = check_data_quality(con)
    assert baseline["ok"], f"спочатку дані мають бути чистими: {baseline['failed']}"
    if row_sql:
        con.execute(row_sql, row_params)
    result = check_data_quality(con)
    assert not result["ok"], f"перевірка {check_name!r} не помітила порушення"
    assert check_name in result["failed"], (
        f"сподівався на {check_name!r}, отримав {result['failed']}"
    )


# ── Базовий стан ───────────────────────────────────────────────────────


def test_clean_data_passes_all_checks(con):
    result = check_data_quality(con)
    assert result["ok"], f"чисті дані мають проходити: {result['failed']}"
    assert len(result["checks"]) >= 6, "усі групи перевірок мають бути присутні"
    assert all(c["ok"] for c in result["checks"])


# ── 1. Дати: ISO або NULL ──────────────────────────────────────────────


def test_rejects_sliced_date_row(con):
    """ПРИЙМАННЯ ЕТАПА: рядок «Apr 05 - 0» має валити тест.

    Це історичний сміття від зрізу рядка `[:10]` (факт F6): воно колись
    потрапило в `start_date` для 86 із 87 хакатонів.
    """
    _assert_fails_on(
        con,
        row_sql="UPDATE hackathons SET start_date = ? WHERE id = 'h1'",
        row_params=["Apr 05 - 0"],
        check_name="start_date ISO або NULL",
    )


def test_rejects_sliced_end_date(con):
    _assert_fails_on(
        con,
        row_sql="UPDATE hackathons SET end_date = ? WHERE id = 'h1'",
        row_params=["- 06, 2024"],
        check_name="end_date ISO або NULL",
    )


def test_accepts_null_dates(con):
    """NULL дозволений — «немає дати» ≠ «зламана дата» (правило етапів 18/19)."""
    con.execute("UPDATE hackathons SET start_date = NULL, end_date = NULL WHERE id = 'h1'")
    assert check_data_quality(con)["ok"]


# ── 2. Призовий фонд: NULL або число ───────────────────────────────────


def test_rejects_unparseable_prize(con):
    _assert_fails_on(
        con,
        row_sql="UPDATE hackathons SET prize_total = ?, prize_amount = NULL WHERE id = 'h1'",
        row_params=["зовсім не схоже на ціну"],
        check_name="prize_total NULL або число",
    )


def test_accepts_null_prize(con):
    con.execute("UPDATE hackathons SET prize_total = NULL, prize_amount = NULL WHERE id = 'h1'")
    assert check_data_quality(con)["ok"]


def test_accepts_non_cash_count_prize(con):
    """«1 non-cash prize» — кількість, а не сума: це НЕ дефект.

    `parse_prize` свідомо повертає для цього None (етап 24), тож без
    спеціального патерна перевірка хибно спрацювала б на кожному такому
    хакатоні.
    """
    con.execute(
        "UPDATE hackathons SET prize_total = '1 non-cash prize', prize_amount = NULL "
        "WHERE id = 'h1'"
    )
    assert check_data_quality(con)["ok"]


# ── 3. award_type заповнений ───────────────────────────────────────────


def test_rejects_missing_award_type(con):
    _assert_fails_on(
        con,
        row_sql="UPDATE projects SET award_type = NULL WHERE id = 'p0'",
        check_name="award_type заповнений (100%)",
    )


def test_rejects_unknown_award_type(con):
    _assert_fails_on(
        con,
        row_sql="UPDATE projects SET award_type = ? WHERE id = 'p0'",
        row_params=["definitely_not_a_type"],
        check_name="award_type заповнений (100%)",
    )


# ── 4. Покриття features ───────────────────────────────────────────────


def test_rejects_missing_feature_row(con):
    _assert_fails_on(
        con,
        row_sql="DELETE FROM features WHERE project_id = 'p0'",
        check_name="features = 100% проєктів",
    )


def test_rejects_orphan_feature_row(con):
    """Ознака без проєкту — теж порушення (непослідовність, а не сміття)."""
    _assert_fails_on(
        con,
        row_sql="""INSERT INTO features (project_id, uses_sponsor_tech, tech_count,
                   has_social_angle, description_length, novelty_score, has_github,
                   sponsor_challenge_match, has_video_demo, competition_density,
                   prize_numeric, semantic_pca_1, semantic_pca_2, semantic_pca_3)
                   VALUES ('немає_такого', FALSE, 1, FALSE, 1, 0.5, FALSE,
                           FALSE, FALSE, 1.0, 1, 0.1, 0.2, 0.3)""",
        check_name="features = 100% проєктів",
    )


# ── 5. Розкид міток ────────────────────────────────────────────────────


def test_rejects_zero_positives(con):
    """Жодного позитиву = селектор переможців зламався (етап 22/23)."""
    _assert_fails_on(
        con,
        row_sql="UPDATE projects SET award_type = 'none'",
        check_name="частка позитивів у діапазоні",
    )


def test_rejects_all_positive(con):
    """Все позитивом = селектор інвертувався."""
    _assert_fails_on(
        con,
        row_sql="UPDATE projects SET award_type = 'grand'",
        check_name="частка позитивів у діапазоні",
    )


def test_label_rate_constants_are_sane():
    assert 0 < POSITIVES_MIN_RATE < POSITIVES_MAX_RATE < 1
    assert POSITIVES_MIN_RATE <= 0.25 <= POSITIVES_MAX_RATE, (
        "поточні дані (~25% у тесті, ~9.5% у базі) мають влазити в діапазон"
    )


# ── 6. Дублікати ───────────────────────────────────────────────────────


def test_rejects_duplicate_project_url(con):
    _assert_fails_on(
        con,
        row_sql="""INSERT INTO projects (id, hackathon_id, title, description,
                   is_winner, project_url, award_type)
                   VALUES ('p_dup', 'h1', 'Дубль', 'Опис', FALSE,
                           'https://devpost.com/software/p0', 'none')""",
        check_name="немає дублікатів project_url",
    )


# ── Реальні дані (локально) ────────────────────────────────────────────


@pytest.mark.skipif(not PROD_DB.exists(),
                    reason="виробничої БД немає (CI: data/ не трекується)")
def test_production_data_passes_all_checks():
    """Ті самі перевірки над СПРАЖНІМИ даними — це і є feedback loop.

    У CI файлу немає (`data/` у `.gitignore`), тому тест пропускається;
    локально він перевіряє реальний стан після кожного скрейпу.
    """
    con = None
    try:
        con = duckdb.connect(str(PROD_DB), read_only=True)
        result = check_data_quality(con)
    except duckdb.Error as e:
        pytest.skip(f"БД недоступна (запущений скрейп?): {e}")
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass
    assert result["ok"], (
        f"виробничі дані не проходять: {result['failed']}. "
        f"Деталі: {result['checks']}"
    )


@pytest.mark.skipif(not PROD_DB.exists(), reason="виробничої БД немає (CI)")
def test_production_label_rate_is_in_range():
    con = None
    try:
        con = duckdb.connect(str(PROD_DB), read_only=True)
        total = con.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        pos = con.execute(
            "SELECT COUNT(*) FROM projects WHERE award_type IN ('grand','track')"
        ).fetchone()[0]
    except duckdb.Error as e:
        pytest.skip(f"БД недоступна: {e}")
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass
    rate = pos / total if total else 0.0
    assert POSITIVES_MIN_RATE <= rate <= POSITIVES_MAX_RATE, (
        f"частка позитивів {rate:.2%} ({pos}/{total}) поза діапазоном "
        f"{POSITIVES_MIN_RATE:.0%}…{POSITIVES_MAX_RATE:.0%}"
    )


def test_accepts_zero_cash_prize_text(con):
    """`$ 0 in cash` — валідне «готівкових призів немає», а не сміття.

    `parse_prize` свідомо повертає None для нуля (етап 19: «$0.00 — це не
    нуль призів, а відсутність сенсу»), тож `prize_amount` тут NULL. Але
    текст сам по собі зрозумілий — наявність валюти це й підтверджує.
    У виробничій базі такі 2 рядки і зловила ця перевірка (етап 26).
    """
    con.execute(
        "UPDATE hackathons SET prize_total = '$ 0 in cash', prize_amount = NULL "
        "WHERE id = 'h1'"
    )
    assert check_data_quality(con)["ok"]
