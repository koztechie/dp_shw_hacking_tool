import sys
from pathlib import Path
import re
import json
from bs4 import BeautifulSoup

# Гарантуємо правильні шляхи імпорту

from src.logger import logger
from src.scraper.http_client import safe_get
from src.scraper.prize_parser import find_prize_text, parse_prize

def _extract_data_from_soup(soup: BeautifulSoup, url: str) -> dict:
    """Базова функція вилучення даних з DOM-дерева."""
    
    # 1. Назва хакатону.
    # На живому Devpost першим `h1` часто є БАНЕР (`<h1 class="header-image">`
    # лише з картинкою) → його текст порожній і назва ставала б `""`
    # (виміряно на golden-фікстурі `hackathon_detail_rich.html`, етап 22).
    # Тому беремо перший непорожній `h1`; якщо такого немає — `Unknown`.
    title = next(
        (h.get_text(strip=True) for h in soup.select("h1") if h.get_text(strip=True)),
        "Unknown",
    )

    # 2. Призовий фонд (спільний ланцюжок фолбеків зі scraper-парсером —
    # див. prize_parser.find_prize_text). Невідомо -> NULL, а НЕ 'Unknown'
    # (етап 19 PLAN_64: «невідомо ≠ нуль»).
    prize = find_prize_text(soup)
    parsed_prize = parse_prize(prize)

    # 3. Теми
    themes = [t.get_text(strip=True) for t in soup.select(".theme-label")]

    # 4. Спонсори (Антикрихкий мульти-селектор з Етапу 24)
    sponsors_images = (
        soup.select("img.sponsor_logo_img") or 
        soup.select("img[class*='sponsor']") or
        soup.select("[id*='sponsor'] img") or
        soup.select(".sponsors img") or
        soup.select(".sponsor img")
    )
    sponsors_list = []
    for img in sponsors_images:
        alt = img.get("alt")
        if alt:
            alt_clean = alt.strip()
            if not any(word in alt_clean.lower() for word in ["devpost", "dft", "for teams"]):
                name = re.sub(r"(?i)\s*logo\s*", "", alt_clean).strip()
                if name and len(name) > 1:
                    sponsors_list.append(name)
    sponsors = list(set(sponsors_list))

    # 5. Текстові блоки для ШІ-аналізу
    criteria_el = soup.select_one("#judging-criteria")
    criteria = criteria_el.get_text(separator=" ", strip=True) if criteria_el else ""

    # `#about` НЕ МАТЧИТЬ на живому Devpost (етап 22, виміряно на фікстурах:
    # 0 із 3). Реальний id — `#challenge-description`. Старий лишається першим.
    about_el = soup.select_one("#about") or soup.select_one("#challenge-description")
    about = about_el.get_text(separator=" ", strip=True) if about_el else ""

    prizes_el = soup.select_one("#prizes")
    prizes_text = prizes_el.get_text(separator=" ", strip=True) if prizes_el else ""

    # 6. Обмеження участі (Ранні фільтри з Етапу 11.1)
    invite_only = False
    students_only = False
    team_required = False

    for info_block in soup.select(".info, .info-with-icon"):
        if "invite only" in info_block.get_text(strip=True).lower():
            invite_only = True
            break

    for li in soup.select("#eligibility-list li"):
        text = li.get_text(strip=True).lower()
        if any(w in text for w in ["student", "high school", "university", "13 to 19"]):
            students_only = True
        if "team required" in text or re.search(r"([2-9])\s*(to|-)\s*\d+\s*members", text):
            team_required = True

    # 7. НОВИЙ ВИПРАВЛЕНИЙ СЕЛЕКТОР ОБКЛАДИНКИ ХАКАТОНУ
    # Спочатку шукаємо реальну картинку банера з тіла сайдбару за вашим точним прикладом
    banner_el = soup.select_one("h1.header-image img") or soup.select_one("#logo-container img")
    banner_url = ""
    if banner_el:
        banner_url = banner_el.get("src", "")
    else:
        # Фолбек на метатег, якщо обкладинка не знайдена у тілі
        meta_el = soup.select_one("meta[property='og:image']")
        if meta_el:
            banner_url = meta_el.get("content", "")

    # 8. Знаходимо URL правил
    rules_el = soup.select_one("a[href$='/rules']")
    rules_url = ""
    if rules_el:
        href = rules_el.get("href", "")
        if href.startswith("http"):
            rules_url = href
        else:
            base_domain = url.split("/project-gallery")[0].rstrip("/")
            rules_url = base_domain + href

    return {
        "url": url,
        "title": title,
        "prize_total": prize,
        "prize_amount": parsed_prize["amount"],
        "prize_currency": parsed_prize["currency"],
        "themes": themes,
        "sponsors": sponsors,
        "judging_criteria": criteria,
        "about": about,
        "prizes_detail": prizes_text,
        "invite_only": invite_only,
        "students_only": students_only,
        "team_required": team_required,
        "rules_url": rules_url,
        "banner_url": banner_url  # Повертаємо точну обкладинку
    }

def parse_hackathon_from_url(url: str) -> dict:
    logger.info(f"Завантаження хакатону: {url}")
    r = safe_get(url)
    if not r or not r.text:
        return {}
    soup = BeautifulSoup(r.text, "lxml")
    return _extract_data_from_soup(soup, url)

def parse_hackathon_from_html(html_content: str, base_url: str = "local_file") -> dict:
    soup = BeautifulSoup(html_content, "lxml")
    return _extract_data_from_soup(soup, base_url)

if __name__ == "__main__":
    test_url = "https://xprize.devpost.com/"
    print(f"🔄 Тестуємо збір точного банера хакарону: {test_url}")
    result = parse_hackathon_from_url(test_url)
    print(f"🔗 Знайдений банер: {result.get('banner_url')}")
