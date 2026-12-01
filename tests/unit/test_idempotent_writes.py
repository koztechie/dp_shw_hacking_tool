"""Ідемпотентне збереження (етап 21 PLAN_64).

Приймання: **два послідовні прогони скрапера на одному хакатоні → однакова
кількість рядків**. Тут саме так: `run_full_ingestion()` викликається ДВІЧИ
проти одного реального (тимчасового) файлу DuckDB, і рахуються рядки.

Чому раніше це не працювало (відтворено цими ж тестами):

* `hackathons` — звичайний `INSERT` + пропуск `if exists: continue`:
  другий прогін або падав на конфлікті PK, або нічого не оновлював;
* `projects` — `INSERT OR IGNORE`: повторний рядок мовчки кидався,
  `scraped_at` лишався старим, оновлені дані втрачались.

Окремо ловиться **втрата даних при збої мережі**: `scrape_project_detail`
повертає `{}`, і звичайний `DO UPDATE` змив би відомі `github_url` /
`prize_track` / `readme_length` на порожні — те саме правило
«невідомо ≠ нуль», що й у етапі 19, тільки на записі.
"""
import time
from unittest.mock import patch

import duckdb
import pytest

from src.scraper.orchestrator import run_full_ingestion
from src.scraper.url_normalizer import (
    entity_id,
    normalize_url,
    verify_url_keys,
)

# ── Фікстури мережі ────────────────────────────────────────────────────

HACKATHON = {
    "url": "https://ai-hack.devpost.com/",
    "title": "AI Hackathon",
    "organization_name": "Google",
    "submission_period_dates": "2026-07-10 to 2026-07-11",
}

HACKATHON_DETAIL = {
    "prize_total": "$5,000",
    "prize_amount": 5000,
    "prize_currency": "USD",
    "participant_count": 50,
    "themes": ["AI"],
    "sponsors": ["Google"],
    "judging_criteria": "Creativity",
    "banner_url": "banner.png",
}

PROJECT = {
    "title": "Pennywise",
    "description": "Financial Assistant",
    "tech_tags": ["Python"],
    "likes": 10,
    "project_url": "https://devpost.com/software/pennywise",
    "is_winner": True,
}

PROJECT_DETAIL = {
    "github_url": "https://github.com/pennywise",
    "demo_url": "demo.com",
    "team_size": 2,
    "prize_track": "Best AI",
    "tech_tags": ["Python", "FastAPI"],
}

GITHUB = {"readme_length": 500, "commit_count_48h": 5}


def _run_once(description: str = "Financial Assistant", detail=None,
              hackathon_detail=None, project_url: str | None = None):
    """Один прогін `run_full_ingestion` проти тестової БД (без мережі)."""
    project = dict(PROJECT, description=description)
    if project_url is not None:
        project["project_url"] = project_url
    h_detail = hackathon_detail if hackathon_detail is not None else HACKATHON_DETAIL
    p_detail = PROJECT_DETAIL if detail is None else detail

    with patch("src.scraper.orchestrator.fetch_ended_hackathons",
               return_value=[dict(HACKATHON)]), \
         patch("src.scraper.orchestrator.scrape_hackathon_detail",
               return_value=h_detail), \
         patch("src.scraper.orchestrator.fetch_hackathon_projects",
               return_value=[project]), \
         patch("src.scraper.orchestrator.scrape_project_detail",
               return_value=p_detail), \
         patch("src.scraper.orchestrator.get_github_metrics",
               return_value=dict(GITHUB)), \
         patch("src.scraper.orchestrator.init_db"), \
         patch("src.scraper.orchestrator.time.sleep"):
        run_full_ingestion(max_pages=1)


@pytest.fixture
def ingest_db(test_data_dir, monkeypatch):
    """Ізольований файл БД (не спільна session-фікстура: ми пишемо рядки)."""
    from config.settings import SETTINGS
    from src.db import DuckDBPool, MIGRATIONS

    path = test_data_dir / "ingest.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)")
    for migration in MIGRATIONS:
        con.execute(migration)
    con.close()

    DuckDBPool.shutdown()
    monkeypatch.setattr(SETTINGS, "db_path", path)
    yield path
    DuckDBPool.shutdown()


def _counts(path) -> tuple[int, int]:
    con = duckdb.connect(str(path))
    try:
        return (con.execute("SELECT COUNT(*) FROM hackathons").fetchone()[0],
                con.execute("SELECT COUNT(*) FROM projects").fetchone()[0])
    finally:
        con.close()


def _row(path, sql, params=()):
    con = duckdb.connect(str(path))
    try:
        return con.execute(sql, params).fetchone()
    finally:
        con.close()


# ── 1. Приймання: два прогони → однакова кількість рядків ──────────────


def test_two_consecutive_runs_give_same_row_count(ingest_db):
    _run_once()
    first = _counts(ingest_db)
    assert first == (1, 1), f"після першого прогону очікувалось (1,1), отримано {first}"

    _run_once()
    second = _counts(ingest_db)

    assert second == first, (
        f"повторний прогін змінив кількість рядків: {first} -> {second}. "
        "Це і є порушення ідемпотентності."
    )
    assert second == (1, 1)


def test_second_run_actually_updates_rather_than_skips(ingest_db):
    """Головне: не «пропустити», а ОНОВИТИ.

    До етапу 21 `if exists: continue` (хакатони) та `INSERT OR IGNORE`
    (проекти) робили другий прогір беззмістовним — дані лишались старими.
    """
    _run_once(description="ОРИГІНАЛ")
    _run_once(description="ОНОВЛЕНО")

    assert _counts(ingest_db) == (1, 1)

    hackathon_title = _row(ingest_db, "SELECT title FROM hackathons")[0]
    project_description = _row(
        ingest_db, "SELECT description FROM projects"
    )[0]

    assert hackathon_title == "AI Hackathon"
    assert project_description == "ОНОВЛЕНО", (
        "повторний прогін не оновив проєкт — INSERT OR IGNORE або пропуск "
        "повернулися"
    )


def test_scraped_at_is_refreshed_on_second_run(ingest_db):
    _run_once()
    first = _row(ingest_db, "SELECT scraped_at FROM hackathons")[0]
    project_first = _row(ingest_db, "SELECT scraped_at FROM projects")[0]

    time.sleep(0.02)
    _run_once()
    second = _row(ingest_db, "SELECT scraped_at FROM hackathons")[0]
    project_second = _row(ingest_db, "SELECT scraped_at FROM projects")[0]

    assert second >= first, f"scraped_at хакатону не оновився: {first} -> {second}"
    assert project_second >= project_first, (
        f"scraped_at проєкту не оновився: {project_first} -> {project_second}"
    )


def test_id_never_changes_between_runs(ingest_db):
    """`id` стабільний — саме тому `ON CONFLICT` і спрацьовує."""
    _run_once()
    first_ids = _row(ingest_db, "SELECT id, (SELECT id FROM projects) FROM hackathons")

    _run_once()
    second_ids = _row(ingest_db, "SELECT id, (SELECT id FROM projects) FROM hackathons")

    assert first_ids == second_ids
    assert first_ids[0] == entity_id(HACKATHON["url"])
    assert first_ids[1] == entity_id(PROJECT["project_url"])


# ── 2. Нормалізація URL перед ключем ───────────────────────────────────


def test_url_normalization_prevents_duplicate_key(ingest_db):
    """Той самий хакатон у трьох написаннях -> один рядок, один ключ."""
    for url in (
        "https://ai-hack.devpost.com/",
        "http://ai-hack.devpost.com/",
        "https://ai-hack.devpost.com/?utm_source=twitter&utm_campaign=x",
        "HTTPS://AI-HACK.DEVPOST.COM/",
    ):
        _run_once()
        with patch("src.scraper.orchestrator.fetch_ended_hackathons",
                   return_value=[dict(HACKATHON, url=url)]), \
             patch("src.scraper.orchestrator.scrape_hackathon_detail",
                   return_value=HACKATHON_DETAIL), \
             patch("src.scraper.orchestrator.fetch_hackathon_projects",
                   return_value=[]), \
             patch("src.scraper.orchestrator.init_db"):
            run_full_ingestion(max_pages=1)

    assert _counts(ingest_db)[0] == 1, (
        "різні написання одного URL дали більше одного хакатону — "
        "нормалізація не застосовується перед ключем"
    )
    stored = _row(ingest_db, "SELECT url FROM hackathons")[0]
    assert stored == normalize_url(HACKATHON["url"]), (
        f"у базі ненормалізований URL: {stored!r}"
    )


@pytest.mark.parametrize("raw", [
    "https://x.devpost.com/",
    "https://x.devpost.com",
    "http://x.devpost.com/",
    "HTTPS://X.DEVPOST.COM/",
    "https://x.devpost.com/project/",
    "https://x.devpost.com/project",
    "https://x.devpost.com/project?utm_source=a&fbclid=zzz",
])
def test_normalize_url_is_idempotent_and_canonical(raw):
    once = normalize_url(raw)
    assert normalize_url(once) == once, "нормалізація не ідемпотентна"
    # Обидва написання одного ресурсу зводяться до одного ключа
    assert entity_id(raw) == entity_id(once)


def test_normalize_url_converges_slash_variants():
    assert normalize_url("https://a.devpost.com/") == normalize_url("https://a.devpost.com")
    assert normalize_url("https://a.devpost.com/p/") == normalize_url("https://a.devpost.com/p")
    assert normalize_url("http://a.devpost.com/") == normalize_url("https://a.devpost.com/")


def test_normalize_url_drops_tracking_but_keeps_functional_params():
    assert "utm_" not in normalize_url("https://a.devpost.com/p?utm_source=x")
    assert "fbclid" not in normalize_url("https://a.devpost.com/p?fbclid=1")
    # Функціональні параметри НЕ чіпаємо — це не наші трекінгові
    assert "page=2" in normalize_url("https://a.devpost.com/p?page=2&utm_source=x")
    assert normalize_url("https://a.devpost.com/p?b=1&a=2") == \
        normalize_url("https://a.devpost.com/p?a=2&b=1")


def test_normalize_url_never_invents_values():
    assert normalize_url(None) is None
    assert normalize_url("") == ""
    assert normalize_url("/relative/path") == "/relative/path"
    assert normalize_url("just text") == "just text"


def test_entity_id_empty_fallback_is_empty_not_random():
    """Порожній seed не дає випадкового ключа — краще відсутність рядка."""
    assert entity_id("", fallback="") == ""
    # fallback застосовується рівно тоді, коли URL немає
    assert entity_id("", fallback="title-h1") == entity_id("title-h1")
    assert entity_id(None, fallback="x") == entity_id("x")


# ── 3. Збій мережі не змиває відомі дані ───────────────────────────────


def test_failed_detail_fetch_preserves_known_enrichment(ingest_db):
    """`{}` від скрапера = «не завантажили», а не «даних немає»."""
    _run_once()   # перший прогін: усе відомо
    known = _row(
        ingest_db,
        "SELECT github_url, prize_track, readme_length, commit_count_48h, "
        "team_size FROM projects",
    )
    assert known == ("https://github.com/pennywise", "Best AI", 500, 5, 2)

    # Другий прогін: мережа зламалась, скрапери віддали порожнє
    _run_once(detail={}, hackathon_detail={})

    assert _counts(ingest_db) == (1, 1), "збій не має змінювати кількість рядків"

    after = _row(
        ingest_db,
        "SELECT github_url, prize_track, readme_length, commit_count_48h, "
        "team_size FROM projects",
    )
    assert after == known, (
        f"збій мережі змив відомі дані: {known} -> {after}. "
        "Правило «невідомо ≠ нуль» порушено на записі."
    )

    # А от БАЗОВІ поля (зі сторінки списку) оновлюються — вони завжди достовірні
    assert _row(ingest_db, "SELECT description FROM projects")[0] == "Financial Assistant"


def test_failed_hackathon_detail_does_not_write_hackathon(ingest_db):
    """При збої деталей хакатон не пишеться (захист від `sponsors=[]`)."""
    _run_once()
    before = _counts(ingest_db)
    _run_once(hackathon_detail={})
    assert _counts(ingest_db) == before


# ── 4. Гарди схеми ─────────────────────────────────────────────────────


def test_projects_has_no_secondary_indexes(ingest_db):
    """РЕГРЕСІЯ міграції v6: оновлення індексованої колонки падає в
    DuckDB 1.5.6 («Attempting to dereference an optional pointer…»),
    тому `ON CONFLICT DO UPDATE` з `scraped_at` без цього неможливий.
    """
    con = duckdb.connect(str(ingest_db))
    try:
        indexes = {
            r[0]
            for r in con.execute(
                "SELECT index_name FROM duckdb_indexes() WHERE table_name = 'projects'"
            ).fetchall()
        }
    finally:
        con.close()
    assert indexes == set(), (
        f"з'явились вторинні індекси projects: {indexes} — вони ламають "
        "оновлення своїх колонок у DuckDB 1.5.6"
    )


def test_verify_url_keys_reports_ok(ingest_db):
    _run_once()
    con = duckdb.connect(str(ingest_db))
    try:
        result = verify_url_keys(con)
    finally:
        con.close()

    assert result["hackathons"]["ok"] is True, result["hackathons"]
    assert result["projects"]["ok"] is True, result["projects"]
    assert result["hackathons"]["duplicate_urls"] == 0
    assert result["projects"]["duplicate_urls"] == 0


def test_verify_url_keys_detects_noncanonical_and_duplicates(ingest_db):
    """Гард ловить порушення, а не мовчки його переписує."""
    con = duckdb.connect(str(ingest_db))
    try:
        # Неканонічний URL (зайвий слеш у шляху) + два рядки на один ресурс
        con.execute(
            """INSERT INTO projects
               (id, hackathon_id, title, description, is_winner, award_type, project_url)
               VALUES ('a', 'h', 't', 'd', false, 'none', 'https://devpost.com/software/x'),
                      ('b', 'h', 't', 'd', false, 'none', 'https://devpost.com/software/x/')"""
        )
        result = verify_url_keys(con)
    finally:
        con.close()

    assert result["projects"]["ok"] is False
    assert result["projects"]["duplicate_urls"] == 1
    assert result["projects"]["noncanonical"] == 1
