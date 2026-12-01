"""Тести парсера сторінки хакатону (етап 12 PLAN_64).

`hackathon_parser.py` — перший етап конвеєру: його помилки стають помилками
всіх наступних ознак (до етапу було покриття 13%). Тут — фікстури HTML для
кожного гілки: три фолбеки призового фонду, спонсори, обмеження участі,
баннер (тіло + og:image), URL правил (абсолютний/відносний), дефолти.
"""
from unittest.mock import patch

from src.analyzer.hackathon_parser import (
    _extract_data_from_soup,
    parse_hackathon_from_html,
    parse_hackathon_from_url,
)

FULL_HTML = """
<html><head><meta property="og:image" content="https://cdn.example/og.png"/></head>
<body>
  <h1>Central Hacks</h1>
  <div class="prize-amount">$10,000</div>
  <span class="theme-label">AI</span>
  <span class="theme-label">Sustainability</span>
  <img class="sponsor_logo_img" alt="Google logo"/>
  <img class="sponsor_logo_img" alt="Devpost"/>
  <img class="sponsor_logo_img" alt="X"/>
  <img class="sponsor_logo_img" alt="Acme Corp"/>
  <div id="judging-criteria">Creativity, Technical Complexity</div>
  <div id="about">A hackathon about things.</div>
  <div id="prizes">$10,000 in prizes</div>
  <div class="info">This is an invite only event</div>
  <ul id="eligibility-list">
    <li>Must be a university student</li>
    <li>Teams of 2 to 4 members required</li>
  </ul>
  <h1 class="header-image"><img src="https://cdn.example/banner.png"/></h1>
  <a href="https://central.devpost.com/rules">Rules</a>
</body></html>
"""


def test_full_page_extracts_all_fields():
    from bs4 import BeautifulSoup

    data = _extract_data_from_soup(BeautifulSoup(FULL_HTML, "lxml"), "https://central.devpost.com")
    assert data["title"] == "Central Hacks"
    assert data["prize_total"] == "$10,000"
    # Число і валюта парсяться окремо (етап 19)
    assert data["prize_amount"] == 10000
    assert data["prize_currency"] == "USD"
    assert data["themes"] == ["AI", "Sustainability"]
    # Спонсори: прибрано 'Devpost', однолітерний 'X' і суфікс 'logo'
    assert set(data["sponsors"]) == {"Google", "Acme Corp"}
    assert "Creativity" in data["judging_criteria"]
    assert "hackathon about things" in data["about"]
    assert "$10,000 in prizes" in data["prizes_detail"]
    assert data["invite_only"] is True
    assert data["students_only"] is True
    assert data["team_required"] is True
    assert data["banner_url"] == "https://cdn.example/banner.png"
    assert data["rules_url"] == "https://central.devpost.com/rules"
    assert data["url"] == "https://central.devpost.com"


def test_prize_fallback_via_prizes_link():
    from bs4 import BeautifulSoup

    html = '<html><body><h1>T</h1><a class="prizes-link" href="/prizes">Prizes $5,000 here</a></body></html>'
    data = _extract_data_from_soup(BeautifulSoup(html, "lxml"), "https://x.devpost.com")
    assert data["prize_total"] == "$5,000"


def test_prize_fallback_via_currency_attribute():
    from bs4 import BeautifulSoup

    html = '<html><body><h1>T</h1><span data-currency-value="2000">2000</span></body></html>'
    data = _extract_data_from_soup(BeautifulSoup(html, "lxml"), "https://x.devpost.com")
    assert data["prize_total"] == "$2000"


def test_prize_unknown_when_all_fallbacks_fail():
    from bs4 import BeautifulSoup

    data = _extract_data_from_soup(BeautifulSoup("<html><body><h1>T</h1></body></html>", "lxml"), "https://x.devpost.com")
    # Етап 19: невідомо -> NULL, а не сентинсель 'Unknown' (правило NULL≠0)
    assert data["prize_total"] is None
    assert data["prize_amount"] is None
    assert data["prize_currency"] is None


def test_banner_falls_back_to_og_image():
    from bs4 import BeautifulSoup

    html = '<html><head><meta property="og:image" content="https://cdn.example/og.png"/></head><body><h1>T</h1></body></html>'
    data = _extract_data_from_soup(BeautifulSoup(html, "lxml"), "https://x.devpost.com")
    assert data["banner_url"] == "https://cdn.example/og.png"


def test_banner_empty_when_nothing_found():
    from bs4 import BeautifulSoup

    data = _extract_data_from_soup(BeautifulSoup("<html><body><h1>T</h1></body></html>", "lxml"), "https://x.devpost.com")
    assert data["banner_url"] == ""


def test_rules_url_relative_is_joined_with_base():
    from bs4 import BeautifulSoup

    html = '<html><body><h1>T</h1><a href="/rules">rules</a></body></html>'
    data = _extract_data_from_soup(BeautifulSoup(html, "lxml"), "https://x.devpost.com/project-gallery")
    assert data["rules_url"] == "https://x.devpost.com/rules"


def test_rules_url_absent_is_empty():
    from bs4 import BeautifulSoup

    data = _extract_data_from_soup(BeautifulSoup("<html><body><h1>T</h1></body></html>", "lxml"), "https://x.devpost.com")
    assert data["rules_url"] == ""


def test_restrictions_absent_are_false():
    from bs4 import BeautifulSoup

    html = "<html><body><h1>T</h1><ul id='eligibility-list'><li>Open to all</li></ul></body></html>"
    data = _extract_data_from_soup(BeautifulSoup(html, "lxml"), "https://x.devpost.com")
    assert data["invite_only"] is False
    assert data["students_only"] is False
    assert data["team_required"] is False


def test_empty_html_yields_defaults():
    data = parse_hackathon_from_html("")
    assert data["title"] == "Unknown"
    assert data["prize_total"] is None, "невідоме має бути NULL, а не 'Unknown'"
    assert data["themes"] == []
    assert data["sponsors"] == []
    assert data["invite_only"] is False


def test_parse_from_html_wrapper_uses_same_extractor():
    data = parse_hackathon_from_html(FULL_HTML, base_url="https://local.test")
    assert data["url"] == "https://local.test"
    assert data["title"] == "Central Hacks"


@patch("src.analyzer.hackathon_parser.safe_get")
def test_parse_from_url_returns_empty_on_failed_fetch(mock_get):
    mock_get.return_value = None
    assert parse_hackathon_from_url("https://x.devpost.com") == {}

    class _R:
        text = ""

    mock_get.return_value = _R()
    assert parse_hackathon_from_url("https://x.devpost.com") == {}


@patch("src.analyzer.hackathon_parser.safe_get")
def test_parse_from_url_uses_response_html(mock_get):
    class _R:
        text = FULL_HTML

    mock_get.return_value = _R()
    data = parse_hackathon_from_url("https://central.devpost.com")
    assert data["title"] == "Central Hacks"
    assert data["prize_total"] == "$10,000"
