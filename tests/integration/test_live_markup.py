"""Детектор ЗМІНИ розмітки живого Devpost (етап 22 PLAN_64).

Поділ відповідальності з `tests/unit/test_golden_fixtures.py`:

* **фікстури** (офлайн) → ловлять регресію НАШОГО парсера. Вони заморожені,
  тому зміни Devpost самі по собі не помітять;
* **цей файл** (мережа) → ловлять саме ЗМІНУ розмітки Devpost — «найімовірніший
  збій» цього проєкту. Якщо Devpost знову перейменує `.entry-badge` чи
  `#prizes-overview`, тут буде червоне, а не тихий `NULL` у базі.

Чому це НЕ в гейті: тест залежить від чужого сервісу (доступність, розмітка,
rate-limit) — гейт має бути відтворюваним офлайн. Тому маркер `requires_api`
виключає його з `check.sh` і CI:

    pytest -m "not requires_api"   # офлайн (гейт)
    pytest -m requires_api         # живий детектор зміни розмітки
"""
from unittest.mock import patch

import httpx
import pytest

pytestmark = pytest.mark.requires_api

TIMEOUT = 30
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; dp-shw-markup-check/1.0)"}

# Ті самі сторінки, що й у фікстурах: очікування звіряються «один в один».
HACKATHONS = [
    "https://urdu-ai-hackathon.devpost.com/",
    "https://openai.devpost.com/",
]
GALLERIES = [
    "https://urdu-ai-hackathon.devpost.com/project-gallery?page=1",
]
PROJECTS = [
    "https://devpost.com/software/nadi-ai-health-context-engine",
]


def _get(url: str):
    resp = httpx.get(url, timeout=TIMEOUT, follow_redirects=True, headers=HEADERS)
    resp.raise_for_status()
    return resp


@pytest.mark.parametrize("url", HACKATHONS)
def test_live_hackathon_detail_still_parsable(url):
    """Приз, учасники й теми мають знаходитися на живій сторінці."""
    from src.scraper.hackathon_detail_scraper import scrape_hackathon_detail

    with patch("src.scraper.hackathon_detail_scraper.safe_get",
               side_effect=lambda *a, **k: _get(url)):
        detail = scrape_hackathon_detail(url)

    assert detail["prize_total"], (
        "ЖОДЕН селектор призу не збігся: `.prize-amount` / `#prizes-overview` / "
        "`a.prizes-link` — розмітку Devpost змінено"
    )
    assert detail["participant_count"] is not None and detail["participant_count"] > 0, (
        "Селектор учасників (`.participants-count` / `a[href$='/participants']`) мертвий"
    )
    assert detail["themes"], "теми (`.theme-label`) зникли"
    assert detail["sponsors"], "спонсори (`.sponsor_logo_img`) зникли"
    assert detail["judging_criteria"], "критерії (#judging-criteria) зникли"


@pytest.mark.parametrize("url", GALLERIES)
def test_live_gallery_still_has_cards(url):
    """Галерея має віддавати картки, і хоча б один має розпізнатись як приз."""
    from src.scraper.projects_scraper import fetch_hackathon_projects

    subdomain = url.split("//", 1)[1].split(".", 1)[0]
    with patch("src.scraper.projects_scraper.safe_get",
               side_effect=lambda u, *a, **k: (
                   _get(u) if "page=1" in u else
                   type("R", (), {"text": "<html></html>", "status_code": 200})()
               )), \
         patch("src.scraper.projects_scraper.time.sleep"):
        projects = fetch_hackathon_projects(subdomain)

    assert projects, f"карток (`.software-entry`) немає — розмітку галереї змінено"
    assert all(p["title"] for p in projects), "назви карток (h5) не читаються"
    assert all(p["project_url"] for p in projects), "посилання на проєкт не читаються"


def test_live_gallery_winner_badge_still_detectable():
    """Бейдж переможця: `.winner-badge` (старий) або `.entry-badge` (живий)."""
    from bs4 import BeautifulSoup

    url = "https://acshacks.devpost.com/project-gallery?page=1"
    soup = BeautifulSoup(_get(url).text, "lxml")
    cards = soup.select(".software-entry")
    assert cards, "карток немає — галерея зовсім інша"
    winners = [c for c in cards if c.select_one(".winner-badge") or c.select_one(".entry-badge")]
    assert winners, (
        "жоден картковий селектор переможця не збігся — "
        "розмітку бейджа змінено"
    )


@pytest.mark.parametrize("url", PROJECTS)
def test_live_project_page_still_parsable(url):
    from src.scraper.project_detail_scraper import scrape_project_detail

    with patch("src.scraper.project_detail_scraper.safe_get",
               side_effect=lambda *a, **k: _get(url)):
        project = scrape_project_detail(url)

    assert project["team_size"] >= 1
    assert project["tech_tags"], "`#built-with li` / `.cp-tag` зникли"


def test_live_analyzer_title_and_description():
    """`h1` і `#challenge-description` мають давати непорожній текст."""
    from src.analyzer.hackathon_parser import parse_hackathon_from_html

    url = "https://openai.devpost.com/"
    html = _get(url).text
    data = parse_hackathon_from_html(html, url)

    assert data["title"] and data["title"] != "Unknown", (
        "назва не знайшлась: перший h1 став порожнім або h1 зникли взагалі"
    )
    assert data["about"], "опис (#about → #challenge-description) не знайшовся"
    assert data["prize_amount"] is None or data["prize_amount"] > 0


def test_live_api_list_still_returns_hackathons():
    """Devpost API — джерело списку завершених хакатонів."""
    data = _get("https://devpost.com/api/hackathons?status=ended&page=1&per_page=24").json()
    hackathons = data.get("hackathons", [])
    assert hackathons, "API не повернув жодного хакатону"
    for key in ("url", "title", "submission_period_dates"):
        assert key in hackathons[0], f"поле {key} зникло в контракті API"
