"""NULL-семантика GitHub-даних (етап 24 PLAN_64).

Правило етапа — **«відсутнє ≠ нуль»** (те саме, що для цін в етапі 19):
`0` для `readme_length` означає «README порожній», а НЕ «не знято через ліміт».
Раніше будь-яка невдача (403/404/ліміт) повертала нулі, і в ознаку потрапляла
хибна «нульова якість» — модель вчилась на вигаданих даних.

Три рівні захисту, усі тут прикриті:
  1. скрапер    -> `None` + `null_reason` замість `0`
  2. екстрактор -> `None` проходить у `features`, а не перетворюється на `0`
  3. запис      -> тимчасовий збій НЕ змиває відомі метрики (див. orchestrator)
"""
from unittest.mock import MagicMock, patch

import pytest

from src.scraper.github_scraper import (
    REASON_FETCH_ERROR,
    REASON_FORBIDDEN,
    REASON_NO_URL,
    REASON_NOT_FOUND,
    REASON_RATE_LIMITED,
    TRANSIENT_REASONS,
    get_github_metrics,
)

ALL_KEYS = {
    "readme_length", "commit_count_48h", "github_stars",
    "repo_size", "repo_issues", "null_reason",
}


def _resp(status, payload=None, headers=None, text=""):
    m = MagicMock()
    m.status_code = status
    m.json.return_value = payload if payload is not None else {}
    m.headers = headers or {}
    m.text = text
    return m


# ── 1. Скрапер: жодного вигаданого нуля ────────────────────────────────


def test_no_url_gives_nulls_not_zeros():
    """Немає репозиторію -> усі метрики NULL + причина, а НЕ 0."""
    for url in ("", None, "https://example.com/not-github", "https://gitlab.com/x/y"):
        result = get_github_metrics(url)
        assert set(result) == ALL_KEYS, url
        for key in ALL_KEYS - {"null_reason"}:
            assert result[key] is None, (url, key, result[key])
        assert result["null_reason"] == REASON_NO_URL


@patch("src.scraper.github_scraper.httpx.get")
def test_repo_not_found_is_null_with_reason(mock_get):
    """404 = відповідь (репозиторій видалено), а не збій: NULL + not_found."""
    mock_get.return_value = _resp(404)
    result = get_github_metrics("https://github.com/user/gone")
    assert result["null_reason"] == REASON_NOT_FOUND
    assert result["github_stars"] is None
    assert result["readme_length"] is None
    assert REASON_NOT_FOUND not in TRANSIENT_REASONS, (
        "404 — відповідь, а не тимчасовий збій: ми НЕ маємо лишати старі значення"
    )


@pytest.mark.parametrize("status", [429])
@patch("src.scraper.github_scraper.httpx.get")
def test_rate_limit_is_null_and_transient(mock_get, status):
    """429 = тимчасовий збій: NULL, причина, і це відомо тимчасове.

    `403` НЕ у параметризації: він має три різні підвипадки (первинний
    ліміт / вторинний ліміть / політика) — вони окремими тестами нижче.
    """
    mock_get.return_value = _resp(status)
    result = get_github_metrics("https://github.com/user/repo")
    assert result["null_reason"] == REASON_RATE_LIMITED
    assert result["readme_length"] is None
    assert REASON_RATE_LIMITED in TRANSIENT_REASONS, (
        "ліміт має бути тимчасовим: запис не смиватиме відомі метрики"
    )


@patch("src.scraper.github_scraper.httpx.get")
def test_secondary_rate_limit_is_distinguished(mock_get):
    """Вторинний (абуз) ліміт — теж ліміт, але НЕ первинний.

    Виміряно 2026-12-02: він спрацював після ~93 запитів/хв, коли первинний
    ліміт ще мав 4185 із 5000. Раніше обидва читались як одне «403».
    """
    mock_get.return_value = _resp(
        403, headers={"x-ratelimit-remaining": "4185"},
        text="You have exceeded a secondary rate limit. Please wait.",
    )
    assert get_github_metrics("https://github.com/u/r")["null_reason"] == REASON_RATE_LIMITED


@patch("src.scraper.github_scraper.httpx.get")
def test_plain_403_is_forbidden_not_rate_limit(mock_get):
    """Звичайний 403 (політика/доступ) — НЕ ліміт: причина `forbidden`."""
    mock_get.return_value = _resp(403, headers={"x-ratelimit-remaining": "4185"},
                                  text="Resource not accessible by integration")
    assert get_github_metrics("https://github.com/u/r")["null_reason"] == REASON_FORBIDDEN


@patch("src.scraper.github_scraper.httpx.get")
def test_primary_rate_limit_detected_by_header(mock_get):
    """Первинний ліміт: `X-RateLimit-Remaining: 0` — головний сигнал."""
    mock_get.return_value = _resp(403, headers={"x-ratelimit-remaining": "0"},
                                  text="API rate limit exceeded")
    assert get_github_metrics("https://github.com/u/r")["null_reason"] == REASON_RATE_LIMITED


@patch("src.scraper.github_scraper.httpx.get")
def test_success_returns_values_and_no_reason(mock_get):
    mock_get.side_effect = [
        _resp(200, {"stargazers_count": 42, "size": 100, "open_issues_count": 7}),
        _resp(200, {"content": "SGVsbG8="}),          # "Hello" = 5
        _resp(200, []),
    ]
    result = get_github_metrics("https://github.com/user/repo")
    assert result["github_stars"] == 42
    assert result["repo_size"] == 100
    assert result["repo_issues"] == 7
    assert result["readme_length"] == 5
    assert result["commit_count_48h"] == 0, "0 комітів за 48 год — СПРАВЖНІЙ нуль"
    assert result["null_reason"] is None


@patch("src.scraper.github_scraper.httpx.get")
def test_missing_readme_is_legit_zero_not_null(mock_get):
    """Репозиторій Є, але README немає -> 0, бо це відомий факт, а не збій."""
    mock_get.side_effect = [
        _resp(200, {"stargazers_count": 1, "size": 1, "open_issues_count": 0}),
        _resp(404),   # README відсутній
        _resp(200, []),
    ]
    result = get_github_metrics("https://github.com/user/repo")
    assert result["readme_length"] == 0, "відсутній README = справжній нуль"
    assert result["null_reason"] is None, "репозиторій знято успішно"


@patch("src.scraper.github_scraper.httpx.get")
def test_network_error_is_transient(mock_get):
    mock_get.side_effect = Exception("connection reset")
    result = get_github_metrics("https://github.com/user/repo")
    assert result["null_reason"] == REASON_FETCH_ERROR
    assert REASON_FETCH_ERROR in TRANSIENT_REASONS


@patch("src.scraper.github_scraper.httpx.get")
def test_empty_repo_409_is_legit_zero_not_rate_limit(mock_get):
    """409 Git Repository is empty -> комітів 0, а НЕ ліміт.

    Баг етапа: без цієї гілки `409` позначався б `rate_limited`, і відмова
    підзапиту відмовляла б ЗАПИС усього набору метрик (включно з уже
    отриманими зірками).
    """
    mock_get.side_effect = [
        _resp(200, {"stargazers_count": 3, "size": 10, "open_issues_count": 0}),
        _resp(404),   # README відсутній -> 0
        _resp(409),   # порожній репозиторій
    ]
    result = get_github_metrics("https://github.com/user/empty")
    assert result["commit_count_48h"] == 0, "порожній репозиторій = справжній нуль"
    assert result["github_stars"] == 3, "метрики з успішного запиту не губимо"
    assert result["null_reason"] is None


def test_all_nulls_come_with_a_reason():
    """NULL без причини = «є дані»; отже будь-який NULL мусить мати причину."""
    with patch("src.scraper.github_scraper.httpx.get", return_value=_resp(404)):
        result = get_github_metrics("https://github.com/user/repo")
    for key in ("readme_length", "commit_count_48h", "github_stars",
                "repo_size", "repo_issues"):
        if result[key] is None:
            assert result["null_reason"] is not None, key


# ── 2. Екстрактор ознак: NULL проходить, а не стає 0 ───────────────────


def test_optional_int_preserves_none_and_zero():
    from src.analyzer.feature_extractor import _optional_int

    assert _optional_int(None) is None
    assert _optional_int(float("nan")) is None
    assert _optional_int("abc") is None
    assert _optional_int(0) == 0, "0 — ЛЕГІТИМНЕ значення, його не можна NULL-ити"
    assert _optional_int(128) == 128
    assert _optional_int(7.0) == 7


def _extract(project_overrides):
    from src.analyzer.feature_extractor import extract_features

    project = {
        "id": "p1", "title": "T", "description": "A long enough description",
        "tech_tags": ["python"], "github_url": None, "likes": 3,
        "readme_length": None, "commit_count_48h": None,
        "github_stars": None, "repo_size": None, "repo_issues": None,
        "github_null_reason": "no_url",
    }
    project.update(project_overrides)
    hackathon = {"id": "h1", "title": "H", "themes": "[]", "sponsors": "[]",
                 "end_date": None, "organizer": "Org"}
    return extract_features(project, hackathon, 1, 1)


def test_metrics_stay_null_in_features():
    """Головне: жодного `int(None or 0)` — NULL лишається NULL."""
    f = _extract({})
    assert f["readme_length"] is None
    assert f["commit_count_48h"] is None
    assert f["github_stars"] is None
    assert f["repo_size"] is None
    assert f["repo_issues"] is None


def test_legit_zero_stays_zero():
    """Справжній 0 (порожній README) не має перетворитись на NULL."""
    f = _extract({"readme_length": 0, "commit_count_48h": 0, "github_stars": 0})
    assert f["readme_length"] == 0
    assert f["commit_count_48h"] == 0
    assert f["github_stars"] == 0


def test_available_flag_reflects_url_and_reason():
    # Немає репозиторію -> прапор опущений
    assert _extract({})["github_metrics_available"] is False
    # Є URL, але метрики не знято (ліміт) -> теж опущений
    assert _extract({
        "github_url": "https://github.com/a/b",
        "github_null_reason": REASON_RATE_LIMITED,
    })["github_metrics_available"] is False
    # Є URL і причини немає -> опущений прапор піднято
    assert _extract({
        "github_url": "https://github.com/a/b",
        "github_null_reason": None,
        "readme_length": 10,
    })["github_metrics_available"] is True


# ── 3. Приймання етапа ──────────────────────────────────────────────────


def test_acceptance_no_false_zero_for_projects_without_github(tmp_path):
    """`count(*) WHERE github_url IS NULL AND readme_length > 0` -> 0.

    Тут перевіряється на тестовій БД через той самий INSERT, що й у
    оркестратора: відсутність репозиторію має давати NULL, а не 0.
    """
    import duckdb

    from src.scraper.orchestrator import _PROJECT_UPSERT

    con = duckdb.connect(str(tmp_path / "acc.duckdb"))
    con.execute("CREATE TABLE projects ("
                "id VARCHAR PRIMARY KEY, hackathon_id VARCHAR, title VARCHAR, "
                "description VARCHAR, tech_tags VARCHAR, team_size INTEGER, "
                "likes INTEGER, github_url VARCHAR, demo_url VARCHAR, "
                "is_winner BOOLEAN, prize_track VARCHAR, award_type VARCHAR, "
                "win_score FLOAT, readme_length INTEGER, commit_count_48h INTEGER, "
                "github_stars INTEGER, repo_size INTEGER, repo_issues INTEGER, "
                "github_null_reason VARCHAR, project_url VARCHAR, "
                "scraped_at TIMESTAMP)")
    try:
        # Проєкт БЕЗ репозиторію: метрики мають бути NULL
        con.execute(_PROJECT_UPSERT[(True, True)], [
            "p-no-gh", "h1", "T", "D", "[]", 1, 0,
            "", None, False, None, None,
            None, None, None, None, None, None, REASON_NO_URL,
            "https://devpost.com/software/x",
        ])
        # Проєкт З репозиторієм і успішно знятими метриками
        con.execute(_PROJECT_UPSERT[(True, True)], [
            "p-gh", "h1", "T", "D", "[]", 1, 0,
            "https://github.com/a/b", None, False, None, None,
            None, 120, 4, 42, 10, 3, None,
            "https://devpost.com/software/y",
        ])
        con.commit()

        violation = con.execute(
            """SELECT COUNT(*) FROM projects
               WHERE (github_url IS NULL OR github_url = '') AND readme_length > 0"""
        ).fetchone()[0]
        assert violation == 0, f"хибні нулі: {violation}"

        no_gh = con.execute(
            "SELECT readme_length, github_stars, github_null_reason FROM projects "
            "WHERE id = 'p-no-gh'"
        ).fetchone()
        assert no_gh == (None, None, REASON_NO_URL), no_gh

        gh = con.execute(
            "SELECT readme_length, github_stars FROM projects WHERE id = 'p-gh'"
        ).fetchone()
        assert gh == (120, 42), gh
    finally:
        con.close()


def test_transient_failure_keeps_known_metrics(tmp_path):
    """Тимчасовий збій (ліміт) НЕ смиватиме відомі метрики на NULL.

    Це й є антикрихкість етапа: під час повного скрейпу квота вичерпується
    посередині, і без цього захисту всі вже отримані значення стали б NULL.
    """
    import duckdb

    from src.scraper.orchestrator import _PROJECT_UPSERT

    con = duckdb.connect(str(tmp_path / "keep.duckdb"))
    con.execute("CREATE TABLE projects ("
                "id VARCHAR PRIMARY KEY, hackathon_id VARCHAR, title VARCHAR, "
                "description VARCHAR, tech_tags VARCHAR, team_size INTEGER, "
                "likes INTEGER, github_url VARCHAR, demo_url VARCHAR, "
                "is_winner BOOLEAN, prize_track VARCHAR, award_type VARCHAR, "
                "win_score FLOAT, readme_length INTEGER, commit_count_48h INTEGER, "
                "github_stars INTEGER, repo_size INTEGER, repo_issues INTEGER, "
                "github_null_reason VARCHAR, project_url VARCHAR, "
                "scraped_at TIMESTAMP)")
    try:
        # 1. Успішний запис: метрики є
        con.execute(_PROJECT_UPSERT[(True, True)], [
            "p1", "h1", "T", "D", "[]", 1, 0,
            "https://github.com/a/b", None, False, None, None,
            None, 500, 9, 77, 5, 2, None,
            "https://devpost.com/software/x",
        ])
        con.commit()

        # 2. Повторний запис, але деталі завантажились, а GitHub відмовив
        #    (github_write=False) -> група GitHub не потрапляє в SET
        con.execute(_PROJECT_UPSERT[(True, False)], [
            "p1", "h1", "ОНОВЛЕНО", "D", "[]", 1, 0,
            "", None, False, None, None,
            None, None, None, None, None, None, REASON_RATE_LIMITED,
            "https://devpost.com/software/x",
        ])
        con.commit()

        row = con.execute(
            "SELECT title, readme_length, github_stars, github_null_reason "
            "FROM projects WHERE id = 'p1'"
        ).fetchone()
        assert row[0] == "ОНОВЛЕНО", "базові поля мають оновитись"
        assert row[1] == 500 and row[2] == 77, (
            f"тимчасовий збій змив метрики: {row}"
        )
        assert row[3] is None, "причина теж лишається: метрики наявні"
    finally:
        con.close()
