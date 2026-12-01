"""Golden-фікстури: тести парсерів на РЕАЛЬНІЙ розмітці Devpost (етап 22 PLAN_64).

Навіщо: Devpost — зовнішня залежність, і зміна її розмітки — найімовірніший
збій проєкту. Раніше тести парсерів використовували **рукописний** HTML
(`<div class="prize-amount">$10,000</div>`), який Devpost давно перестав
віддавати — і всі тести були зеленими, хоча в реальності:
`prize_total=None`, `participant_count=None`, `is_winner=False` для всіх.

Перші справжні фікстури (2026-12-01) зловили **5 реальних дефектів**:

    `.prize-amount`        -> мертвий (0 із 3 сторінок)
    `.participants-count`  -> мертвий (0 із 3)
    `.winner-badge`        -> мертвий (0 із 3 галерей)
    `#about`               -> мертвий (0 із 3)
    перший `h1`            -> часто БАНЕР із порожнім текстом -> title = ""

Плюс `parse_prize("1 non-cash prize")` давав би `amount=1` (лічильник призів
замість суми). Усі п'ять виправлено в етапі 22 — і прикрито цими тестами.

МЕРЕЖА НЕ ПОТРІБНА: `safe_get` підміняється фікстурою. Тому
`pytest -m "not requires_api"` проходить офлайн (приймання етапу).
Живий Devpost дивиться `tests/integration/test_live_markup.py` (маркер
`requires_api`) — він і лапає ЗМІНУ розмітки; тут же ловиться регресія
НАШОГО парсера.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

# ── Хелпери ─────────────────────────────────────────────────────────────


def html(name: str) -> str:
    return (FIXTURES / "html" / name).read_text(encoding="utf-8")


def json_fixture(name: str) -> dict:
    return json.loads((FIXTURES / "json" / name).read_text(encoding="utf-8"))


def response(text: str, status: int = 200) -> MagicMock:
    m = MagicMock()
    m.text = text
    m.status_code = status
    return m


def detail_of(fixture: str) -> dict:
    """`scrape_hackathon_detail` проти фікстури."""
    from src.scraper.hackathon_detail_scraper import scrape_hackathon_detail

    with patch("src.scraper.hackathon_detail_scraper.safe_get",
               return_value=response(html(fixture))):
        return scrape_hackathon_detail("https://fixture.devpost.com/")


def gallery_of(fixture: str) -> list[dict]:
    """`fetch_hackathon_projects`: перша сторінка — фікстура, далі — пусто."""
    from src.scraper.projects_scraper import fetch_hackathon_projects

    def _get(url, *args, **kwargs):
        if "page=1" in url:
            return response(html(fixture))
        return response("<html><body></body></html>")  # «більше немає карток»

    with patch("src.scraper.projects_scraper.safe_get", side_effect=_get), \
         patch("src.scraper.projects_scraper.time.sleep"):
        return fetch_hackathon_projects("fixture")


def project_of(fixture: str) -> dict:
    from src.scraper.project_detail_scraper import scrape_project_detail

    with patch("src.scraper.project_detail_scraper.safe_get",
               return_value=response(html(fixture))):
        return scrape_project_detail("https://devpost.com/software/fixture")


# ── 0. Фікстури самі по собі ───────────────────────────────────────────


REQUIRED_FIXTURES = [
    "json/hackathon_list_api.json",      # ① список завершених (Devpost API)
    "html/hackathon_detail.html",        # ② детальна: приз без суми
    "html/hackathon_detail_rich.html",   # ③ детальна: повні дані + гроші
    "html/hackathon_detail_alt.html",    # ④ детальна: інший формат
    "html/project_gallery.html",         # ⑤ галерея проєктів
    "html/project_gallery_winners.html", # # галерея З переможцями
    "html/project_gallery_empty.html",   # ⑦ галерея з ПОРОЖНІМ результатом
    "html/project_page.html",            # ⑧ сторінка проєкту
    "html/project_page_winner.html",     # ⑨ сторінка переможця
    "html/project_page_empty.html",      # ⑩ сторінка з ПОРОЖНІМИ даними
]


@pytest.mark.parametrize("rel", REQUIRED_FIXTURES)
def test_fixture_exists_and_is_substantial(rel):
    """Фікстура не має бути заглушкою — інакше гард мовчки нічого не ловить."""
    path = FIXTURES / rel
    assert path.exists(), f"немає фікстури {rel} (scripts/fetch_fixtures.py)"
    size = path.stat().st_size
    assert size > 5_000, f"{rel} занадто мала ({size} байт) — схоже на заглушку"
    assert size < 400_000, f"{rel} завелика ({size} байт) — скрипти не прибрані?"


@pytest.mark.parametrize("rel", REQUIRED_FIXTURES)
def test_fixture_is_normalized_no_tokens(rel):
    """Крок ② етапа: токени й персональні дані прибрано.

    Перевіряємо через парсер, а не через рядковий пошук: lxml переупорядковує
    атрибути (`content` перед `name`), тому зсув у тексті — хибний сигнал.
    """
    from bs4 import BeautifulSoup

    text = (FIXTURES / rel).read_text(encoding="utf-8")
    if rel.endswith(".json"):
        assert "<script" not in text.lower()
        return

    assert "REDACTED" in text, f"{rel}: немає сліду нормалізації — фікстура, можливо, сира"

    soup = BeautifulSoup(text, "lxml")
    # Скрипти заборонені, КРІМ JSON-LD: це структуровані дані schema.org
    # (не код і не токен), і саме в них лежать `startDate`/`endDate`
    # хакатону — джерело дат для ретро-скрапінгу (етап 23).
    stray_scripts = [
        s for s in soup.find_all("script")
        if (s.get("type") or "").lower() != "application/ld+json"
    ]
    assert not stray_scripts, (
        f"{rel}: лишились скрипти (токени): "
        f"{[s.get('type') or s.get('src') for s in stray_scripts][:3]}"
    )
    assert not soup.find_all("style"), f"{rel}: лишились стилі"

    meta = soup.find("meta", attrs={"name": "csrf-token"})
    if meta is not None:
        assert meta.get("content") == "REDACTED", (
            f"{rel}: CSRF-токен не замінено: {meta.get('content')!r}"
        )
    # Жодне поле форми не має нести токен
    for field in soup.select("input[name='authenticity_token']"):
        assert field.get("value") in (None, "REDACTED"), f"{rel}: токен у формі"
    # Email-адрес не має лишитись (нормалізація підміняє їх на user@example.com)
    import re

    assert not re.search(r"[\w.+-]+@[\w-]+\.(?!example\.com)[A-Za-z]{2,}", text), (
        f"{rel}: лишилась email-адреса"
    )


# ── ① Список завершених хакатонів (Devpost API) ────────────────────────


def test_hackathon_list_api_parses():
    data = json_fixture("hackathon_list_api.json")
    assert set(data) >= {"hackathons", "meta"}
    hackathons = data["hackathons"]
    assert len(hackathons) == 24, "per_page=24, отже рівно 24 записи"

    first = hackathons[0]
    # ОЧІКУВАНІ ЗНАЧЕННЯ: назва, URL, організатор — щоб регресія парсера
    # (або зміна контракту API) не пройшла мовчки.
    assert first["title"] == "Global AI Builder’s Challenge"
    assert first["url"] == "https://global-ai-builders-challenge.devpost.com/"
    assert first["organization_name"] == "Refactor The World"
    assert first["submission_period_dates"] == "Nov 21 - 28, 2026"

    # Контракт полів, які реально споживає orchestrator
    for key in ("url", "title", "organization_name", "submission_period_dates"):
        assert all(key in h for h in hackathons), f"поле {key} зникає в якомусь записі"


# ── ②③④ Детальна сторінка хакатону ────────────────────────────────────


def test_detail_rich_full_data():
    """Найбагатша сторінка: грошовий приз, учасники, теми, спонсори."""
    d = detail_of("hackathon_detail_rich.html")

    assert d["prize_total"] == "$ 100,000 in prizes"
    assert d["prize_amount"] == 100000, "сума має бути 100000, а НЕ 100"
    assert d["prize_currency"] == "USD"
    # Живий лічильник: фікстуру оновлено 2026-12-01, значення заморожене тут.
    # Після `scripts/fetch_fixtures.py` число може зсунутись на одиниці —
    # саме тому воно і зазначене точно: зсув має бути видно в git diff.
    assert d["participant_count"] == 46641
    assert d["themes"] == ["Machine Learning/AI", "DevOps", "Productivity"]
    assert sorted(d["sponsors"]) == ["OpenAI"]
    assert d["judging_criteria"].startswith("Judging Criteria")


def test_detail_non_cash_prize_is_null_not_count():
    """«1 non-cash prize» — це КІЛЬКІСТЬ, а не сума: `amount` має бути NULL.

    Головне правило «невідомо ≠ нуль» у зворотний бік: хибне 1 отруює
    середнє сильніше, ніж чесний NULL.
    """
    d = detail_of("hackathon_detail.html")

    assert d["prize_total"] == "1 non-cash prize", "raw-текст зберігаємо як є"
    assert d["prize_amount"] is None, "1 non-cash prize НЕ є сумою 1"
    assert d["prize_currency"] is None
    assert d["participant_count"] == 24
    assert sorted(d["sponsors"]) == ["Google Cloud", "Major League Hacking"]
    assert len(d["themes"]) == 3


def test_detail_alt_students_only():
    d = detail_of("hackathon_detail_alt.html")
    assert d["prize_total"] == "4 non-cash prizes"
    assert d["prize_amount"] is None
    assert d["participant_count"] == 16
    assert sorted(d["sponsors"]) == [
        "#ROOT", "BITS", "Blekinge student union", "Google", "MLH",
    ]
    assert d["students_only"] is True, "eligibility-блок має розпізнаватись"
    assert d["invite_only"] is False


# ── ⑤⑥⑦ Галерея проєктів ──────────────────────────────────────────────


def test_gallery_parses_titles_and_urls():
    g = gallery_of("project_gallery.html")
    assert len(g) == 5
    assert [p["title"] for p in g] == [
        "flashai-studio",
        "My First Low-code No code project Portfolio",
        "CreativeGen Studio",
        "A single page portfolio",
        "iTaqiZ Portfolio — AI & Data Science",
    ]
    assert g[0]["project_url"] == "https://devpost.com/software/flashai-studio"
    assert g[4]["project_url"] == "https://devpost.com/software/itaqiz-portfolio-ai-data-science"


def test_gallery_detects_winners_via_entry_badge():
    """Реальна розмітка бейджа: `<aside class="entry-badge">Winner</aside>`.

    Старий `.winner-badge` мертвий (0 із 3 галерей) — без фікстур цього
    ніхто б не помітив: `is_winner` став би False для всіх проєктів.
    """
    g = gallery_of("project_gallery_winners.html")
    assert len(g) == 8
    winners = [p["title"] for p in g if p["is_winner"]]
    assert winners == ["J++", "Medical Triage", "escape the school", "Launch&Land"]
    assert len(g) - len(winners) == 4, "решта — не переможці, їх теж треба бачити"


def test_gallery_of_plain_hackathon():
    """Звичайна галерея: переможців 4 із 5 (не 0 і не 5)."""
    g = gallery_of("project_gallery.html")
    assert [p["is_winner"] for p in g] == [True, True, True, True, False]


def test_gallery_empty_returns_no_cards():
    """Сторінка з порожнім результатом (сторінка 2) — не падає, не вигадує."""
    from src.scraper.projects_scraper import fetch_hackathon_projects

    with patch("src.scraper.projects_scraper.safe_get",
               return_value=response(html("project_gallery_empty.html"))), \
         patch("src.scraper.projects_scraper.time.sleep"):
        assert fetch_hackathon_projects("fixture") == []


# ── ⑧⑨⑩ Сторінка проєкту ──────────────────────────────────────────────


def test_project_page_winner_with_github():
    p = project_of("project_page_winner.html")
    assert p["prize_track"] == "1st Place - Grand", "`span.winner` на живій розмітці"
    assert p["github_url"] == "https://github.com/shaileshdev4/drygate"
    assert p["team_size"] == 1
    assert {"docker", "groq", "next.js"} <= set(p["tech_tags"])


def test_project_page_non_github_winner():
    p = project_of("project_page.html")
    assert p["prize_track"] == "Google Swag Kit"
    assert p["github_url"] is None, "GitHub немає — NULL, а не порожній рядок"
    assert p["demo_url"] == "https://flashai-studio.netlify.app/"
    assert {"ai", "apis", "cloud"} <= set(p["tech_tags"]), "`#built-with li` живий"


def test_project_page_with_empty_data():
    """Порожня сторінка: чесні None, нічого не вигадується."""
    p = project_of("project_page_empty.html")
    assert p["prize_track"] is None, "немає бейджа — отже, не переможець"
    assert p["github_url"] is None
    assert p["demo_url"] is None
    # 2 учасники: `.software-team-member` (старий `.members .user-profile`
    # повертав би 1 — саме цей тест і зловив мертвий селектор, етап 23)
    assert p["team_size"] == 2
    assert set(p["tech_tags"]) == {"angular.js", "python"}


# ── Analyzer-парсер (використовує той самий HTML) ──────────────────────


@pytest.mark.parametrize("fixture, title, amount", [
    ("hackathon_detail.html", "Urdu AI Hackathon - Kick-off Session", None),
    ("hackathon_detail_rich.html", "OpenAI Build Week", 100000),
])
def test_analyzer_parses_title_and_prize(fixture, title, amount):
    from src.analyzer.hackathon_parser import parse_hackathon_from_html

    h = parse_hackathon_from_html(html(fixture), "https://fixture.devpost.com/")
    assert h["title"] == title, (
        "перший h1 на живому Devpost часто є банером із порожнім текстом — "
        "без виправлення (етап 22) назва була б ''"
    )
    assert h["prize_amount"] == amount
    assert len(h["themes"]) == 3
    assert h["about"], "опис має знаходитись у #challenge-description"


def test_analyzer_reads_live_description_block():
    """`#about` мертвий на живому Devpost — реальний id `#challenge-description`."""
    from src.analyzer.hackathon_parser import parse_hackathon_from_html

    h = parse_hackathon_from_html(html("hackathon_detail.html"),
                                  "https://fixture.devpost.com/")
    assert h["about"].startswith("Assalam-o-Alaikum Rawalpindi!")


def test_analyzer_keeps_old_markup_working():
    """Обидва селектори живі: старий (`#about`) не можна прибрати."""
    from bs4 import BeautifulSoup

    from src.analyzer.hackathon_parser import _extract_data_from_soup

    soup = BeautifulSoup(
        '<html><body><h1>Old Markup</h1><div id="about">Старий опис.</div></body></html>',
        "lxml",
    )
    assert _extract_data_from_soup(soup, "https://x.devpost.com")["about"] == "Старий опис."


# ── Антикрихкість: ланцюжок фолбеків не має лишатися повністю мертвим ─


@pytest.mark.parametrize("fixture", [
    "hackathon_detail.html", "hackathon_detail_rich.html", "hackathon_detail_alt.html",
])
def test_prize_fallback_chain_matches_live_markup(fixture):
    """Хоча б ОДИН селектор ланцюжка має збігтися з живою розміткою.

    Це і є «фікстури = детектор зміни, а не здогад»: якщо Devpost знову
    змінить розмітку, тут буде `None`, а не тихий нуль у базі.
    """
    from bs4 import BeautifulSoup

    from src.scraper.prize_parser import find_prize_text

    assert find_prize_text(BeautifulSoup(html(fixture), "lxml")) is not None


@pytest.mark.parametrize("fixture", [
    "project_gallery.html", "project_gallery_winners.html",
])
def test_winner_selector_matches_live_gallery(fixture):
    """Хоча б один із двох селекторів переможця має працювати."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html(fixture), "lxml")
    cards = soup.select(".software-entry")
    assert cards, f"у {fixture} немає карток — галерея зовсім інша"
    found = any(card.select_one(".winner-badge") or card.select_one(".entry-badge")
                for card in cards)
    assert found, (
        f"у {fixture} жоден картковий селектор переможця не збігся — "
        "розмітку Devpost змінено, оновіть фікстури й селектори"
    )


# ── Дати з JSON-LD (етап 23 PLAN_64) ───────────────────────────────────
#
# API-список більше не віддає наших старих хакатонів (виміряно: 10 із 87
# після 60 сторінок), а дати потрібні для ознаки `days_before_deadline`.
# Джерело — schema.org на САМІЙ сторінці, воно є на кожній (перевірка 20/20).


@pytest.mark.parametrize("fixture, start, end", [
    ("hackathon_detail.html", "2026-05-21", "2026-05-26"),
    ("hackathon_detail_rich.html", "2026-07-13", "2026-07-21"),
    ("hackathon_detail_alt.html", "2026-04-28", "2026-04-28"),
])
def test_json_ld_dates_on_detail_fixtures(fixture, start, end):
    """ОЧІКУВАНІ ЗНАЧЕННЯ: ISO-дати періоду подачі з JSON-LD."""
    from bs4 import BeautifulSoup

    from src.scraper.period_parser import dates_from_json_ld

    result = dates_from_json_ld(BeautifulSoup(html(fixture), "lxml"))
    assert result == {"start": start, "end": end, "ok": True}, fixture


def test_scrape_detail_exposes_dates():
    """`scrape_hackathon_detail` має повертати дати — їх же чекає оркестратор."""
    d = detail_of("hackathon_detail.html")
    assert d["start_date"] == "2026-05-21"
    assert d["end_date"] == "2026-05-26"


def test_json_ld_dates_are_iso_not_sliced():
    """Головний інваріант F6: ніколи не різати рядок [:10]."""
    from bs4 import BeautifulSoup

    from src.scraper.period_parser import dates_from_json_ld

    # JSON-LD без дат — чесний ok=False, а не вигадані дати
    soup = BeautifulSoup(
        '<html><body><script type="application/ld+json">'
        '{"@type": ["Event","Hackathon"], "name": "x"}'
        "</script></body></html>",
        "lxml",
    )
    assert dates_from_json_ld(soup) == {"start": None, "end": None, "ok": False}

    # Некоректна дата в JSON-LD не проходить
    soup = BeautifulSoup(
        '<html><body><script type="application/ld+json">'
        '{"@type": ["Event"], "startDate": "2026-13-45T00:00:00"}'
        "</script></body></html>",
        "lxml",
    )
    assert dates_from_json_ld(soup)["start"] is None


def test_json_ld_dates_survive_normalization():
    """Нормалізація фікстур не має з'їсти JSON-LD (інакше дати не покриті)."""
    for fixture in ("hackathon_detail.html", "hackathon_detail_rich.html"):
        assert "application/ld+json" in html(fixture), fixture
        assert "startDate" in html(fixture), fixture


# ── Розмір команди: 6-й мертвий селектор (етап 23) ─────────────────────
#
# `.members .user-profile` = 0 збігів і на фікстурах, і на живих сторінках.
# Реальна розмітка — `.software-team-member`. Без виправлення `team_size`
# дорівнював би 1 завжди, тобто ознака `team_size` з `ML_FEATURES` була б
# константою (виміряно: 1 із 18 ознак — константа саме через це).


def test_team_size_uses_live_member_selector():
    """ОЧІКУВАНІ ЗНАЧЕННЯ: кількість `.software-team-member`."""
    assert project_of("project_page.html")["team_size"] == 1
    assert project_of("project_page_winner.html")["team_size"] == 1
    # Ця фікстура має ДВОХ учасників — старий селектор повертав би 1
    assert project_of("project_page_empty.html")["team_size"] == 2


def test_team_size_falls_back_to_one_when_no_members():
    """Без жодного селектора учасників — 1, а не 0 і не None."""
    from unittest.mock import MagicMock, patch

    from src.scraper.project_detail_scraper import scrape_project_detail

    empty = MagicMock(text="<html><body><h1>X</h1></body></html>", status_code=200)
    with patch("src.scraper.project_detail_scraper.safe_get", return_value=empty):
        assert scrape_project_detail("https://x.devpost.com/software/y")["team_size"] == 1


def test_team_size_old_selector_still_works():
    """Обидва селектори живі: старий (`.members`) не можна прибрати."""
    from unittest.mock import MagicMock, patch

    from src.scraper.project_detail_scraper import scrape_project_detail

    old_markup = MagicMock(text="""
        <html><body>
        <div class="members"><span class="user-profile">A</span>
        <span class="user-profile">B</span><span class="user-profile">C</span></div>
        </body></html>
    """, status_code=200)
    with patch("src.scraper.project_detail_scraper.safe_get", return_value=old_markup):
        assert scrape_project_detail("https://x.devpost.com/software/y")["team_size"] == 3
