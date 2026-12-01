import sys
from pathlib import Path
import re
import json
from bs4 import BeautifulSoup

# Гарантуємо правильні шляхи імпорту

from src.logger import logger
from src.scraper.http_client import safe_get
from src.scraper.period_parser import dates_from_json_ld
from src.scraper.prize_parser import find_prize_text, parse_prize

def scrape_hackathon_detail(url: str) -> dict:
    """Парсить деталі хакатону для фонової бази даних."""
    logger.info(f"Збір деталей для хакатону за адресою: {url}")
    
    response = safe_get(url)
    if not response or not response.text:
        logger.error(f"Не вдалося отримати HTML-вміст для {url}")
        return {}
        
    try:
        soup = BeautifulSoup(response.text, "lxml")

        # 1. Призовий фонд: raw-текст + число/валюта (етап 19 PLAN_64).
        # Невідомо -> NULL, а НЕ 'Unknown' (правило «невідомо ≠ нуль»).
        # Ланцюжок фолбеків спільний з analyzer/hackathon_parser — див.
        # prize_parser.find_prize_text (етап 22: `.prize-amount` мертвий
        # на живому Devpost, виміряно на golden-фікстурах).
        prize = find_prize_text(soup)
        parsed_prize = parse_prize(prize)

        # 2. Теми
        themes = [t.get_text(strip=True) for t in soup.select(".theme-label")]

        # 3. Спонсори (мульти-селектор)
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

        # 4. Критерії оцінювання
        criteria_el = soup.select_one("#judging-criteria")
        criteria = criteria_el.get_text(separator=" ", strip=True) if criteria_el else ""

        # 5. Кількість учасників: 0 більше НЕ означає «немає даних»
        # (0 = реальне «нема учасників», а це хибна ознака) — відсутність -> NULL.
        #
        # `.participants-count` теж НЕ МАТЧИТЬ на живому Devpost (етап 22,
        # виміряно на фікстурах: 0 із 3). Реальна розмітка — лінк у навігації
        # «Participants (46642)». Цифри видобуваються тим самим `re.sub`,
        # тому старий і новий формат дають однаковий результат.
        participants_el = (
            soup.select_one(".participants-count")
            or soup.select_one("a[href$='/participants']")
        )
        participants = None
        if participants_el:
            clean_digits = re.sub(r"\D", "", participants_el.get_text(strip=True))
            participants = int(clean_digits) if clean_digits else None

        # 6. Обмеження участі (Eligibility)
        invite_only = False
        students_only = False
        team_required = False

        for info_block in soup.select(".info, .info-with-icon"):
            if "invite only" in info_block.get_text(strip=True).lower():
                invite_only = True
                break

        eligibility_items = soup.select("#eligibility-list li")
        for li in eligibility_items:
            text = li.get_text(strip=True).lower()
            if any(w in text for w in ["student", "high school", "university", "13 to 19"]):
                students_only = True
            if "team required" in text or re.search(r"([2-9])\s*(to|-)\s*\d+\s*members", text):
                team_required = True

        # 7. Мультимодальність: вилучення URL банера за вашим прикладом верстки
        banner_el = soup.select_one("h1.header-image img") or soup.select_one("#logo-container img")
        banner_url = ""
        if banner_el:
            banner_url = banner_el.get("src", "")
        else:
            meta_el = soup.select_one("meta[property=\"og:image\"]")
            if meta_el:
                banner_url = meta_el.get("content", "")

        # 7. Дати періоду подачі з JSON-LD schema.org (етап 23 PLAN_64).
        # API-список більше не дає наших старих хакатонів (виміряно: 10 із 87),
        # а ці дані є на КОЖНІЙ сторінці. Повертаємо ISO `YYYY-MM-DD`;
        # невідоме -> None (див. period_parser.iso_date: ніколи [:10] на вилучений).
        dates = dates_from_json_ld(soup)

        return {
            "url": url,
            "start_date": dates["start"],
            "end_date": dates["end"],
            "prize_total": prize,
            "prize_amount": parsed_prize["amount"],
            "prize_currency": parsed_prize["currency"],
            "themes": themes,
            "sponsors": sponsors,
            "judging_criteria": criteria,
            "participant_count": participants,
            "invite_only": invite_only,
            "students_only": students_only,
            "team_required": team_required,
            "banner_url": banner_url
        }
        
    except Exception as e:
        logger.error(f"Помилка під час парсингу сторінки {url}: {e}")
        return {}
