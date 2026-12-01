"""Парсер періоду подачі заявок Devpost (етап 12 PLAN_64).

Чому окремий модуль: раніше `orchestrator.py` різав рядок `[:10]` / `[-10:]`,
через що в базу потрапляло сміття виду `start_date='Apr 05 - 0'`,
`end_date='- 06, 2024'` (перевірено на реальних 87 рядках, факт F6).
Зламана дата = зламана ознака `days_before_deadline` = отруєний прогноз.

Підтримувані формати (у тому, що реально віддає Devpost API і тестові фікстури):

    "Apr 05 - Jun 06, 2024"      -> ("2024-04-05", "2024-06-06")
    "Dec 20 - Jan 05, 2025"      -> ("2024-12-20", "2025-01-05")  # перехід року
    "2026-07-10 to 2026-07-11"   -> ("2026-07-10", "2026-07-11")
    "Jan 15, 2024"               -> ("2024-01-15", "2024-01-15")
    "Ongoing"                    -> (None, None)  <- формат розпізнано, дат немає
    "" / None                    -> (None, None)  <- дат у джерелі не було
    "Apr 05 - 0" (сміття)       -> (None, None)  <- НЕ зрозуміли: ok=False

Правило: ніколи не повертати частину вихідного рядка — або ISO-дата, або None.

`ok` (див. `parse_submission_period_detailed`) — прапорець якості для колонки
`hackathons.date_parse_ok` (міграція v3, етап 18 PLAN_64):
    True  = формат розпізнано (включно з "Ongoing" і порожнім полем)
    False = рядок дат був, але ми його не зрозуміли -> сигнал для якості даних
"""
import json
import re
from datetime import date, datetime

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

# Формати БЕЗ конкретних дат, які Devpost віддає для активних хакатонів.
# Розпізнали — отже, ok=True (дат немає, але це не наш дефект).
_NO_DATE_VALUES = {"ongoing"}

# "Apr 05 - Jun 06, 2024" або "Apr 5-Jun 6, 2024"
_RANGE_RE = re.compile(
    r"^(?P<s_mon>[A-Za-z]{3,9})\.?\s+(?P<s_day>\d{1,2})\s*[-–—]\s*"
    r"(?P<e_mon>[A-Za-z]{3,9})\.?\s+(?P<e_day>\d{1,2}),?\s+(?P<year>\d{4})$"
)
# "2026-07-10 to 2026-07-11" або "2026-07-10 – 2026-07-11"
_ISO_RANGE_RE = re.compile(
    r"^(?P<start>\d{4}-\d{2}-\d{2})\s+(?:to|–|-|—)\s+(?P<end>\d{4}-\d{2}-\d{2})$"
)
_ISO_ONE_RE = re.compile(r"^(?P<start>\d{4}-\d{2}-\d{2})$")
# "Jan 15, 2024"
_SINGLE_RE = re.compile(r"^(?P<mon>[A-Za-z]{3,9})\.?\s+(?P<day>\d{1,2}),?\s+(?P<year>\d{4})$")


def _iso(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:  # 30 лютого, 13 місяць тощо
        return None


def _month_num(name: str) -> int | None:
    return _MONTHS.get(name[:3].lower())


def parse_submission_period_detailed(raw) -> dict:
    """Повертає `{"start", "end", "ok"}` — з прапорцем якості парсингу.

    `ok=False` лише тоді, коли РЯНОК ДАТ БУВ, але ми його не зрозуміли
    (сміття від зрізу, новий формат, невалідна дата). Порожнє поле і
    "Ongoing" — це `ok=True`: дат немає, але це не наш дефект.
    """
    # 1) Дат у джерелі не було — не наш дефект
    if not raw or not isinstance(raw, str):
        return {"start": None, "end": None, "ok": True}

    text = " ".join(raw.strip().split())
    if not text:
        return {"start": None, "end": None, "ok": True}

    # 2) Формат без конкретних дат ("Ongoing")
    if text.lower() in _NO_DATE_VALUES:
        return {"start": None, "end": None, "ok": True}

    m = _ISO_RANGE_RE.match(text)
    if m:
        return {"start": m.group("start"), "end": m.group("end"), "ok": True}

    m = _ISO_ONE_RE.match(text)
    if m:
        return {"start": m.group("start"), "end": m.group("start"), "ok": True}

    m = _RANGE_RE.match(text)
    if m:
        s_month = _month_num(m.group("s_mon"))
        e_month = _month_num(m.group("e_mon"))
        if not s_month or not e_month:
            return {"start": None, "end": None, "ok": False}
        year = int(m.group("year"))
        start = _iso(year, s_month, int(m.group("s_day")))
        end = _iso(year, e_month, int(m.group("e_day")))
        if not start or not end:
            # Один із кінців невалідний ("Apr 31") -> період невідомий у цілому,
            # а не «половинка діапазону» (чесність важливіша за частковість)
            return {"start": None, "end": None, "ok": False}
        if end < start:
            # Перехід року: "Dec 20 - Jan 05, 2025" -> початок у 2024
            start = _iso(year - 1, s_month, int(m.group("s_day")))
        return {"start": start, "end": end, "ok": True}

    m = _SINGLE_RE.match(text)
    if m:
        month = _month_num(m.group("mon"))
        one = _iso(int(m.group("year")), month, int(m.group("day"))) if month else None
        if not one:
            return {"start": None, "end": None, "ok": False}
        return {"start": one, "end": one, "ok": True}

    # 3) Невідомий формат (сміття від зрізу, новий формат Devpost):
    #    НІКОЛИ частину рядка — тільки чесний None і сигнал ok=False
    return {"start": None, "end": None, "ok": False}


def parse_submission_period(raw) -> tuple[str | None, str | None]:
    """Сумісна обгортка: `(start_iso, end_iso)` для наявних викликів/тестів."""
    result = parse_submission_period_detailed(raw)
    return result["start"], result["end"]


# ── JSON-LD: дати зі СТОРІНКИ хакатону (етап 23 PLAN_64) ──────────────
#
# Навіщо окреме джерело: API-список `devpost.com/api/hackathons` віддає
# `submission_period_dates`, але наші старі записи вже ВИПАЛИ з нього —
# виміряно на виробничій БД 2026-12-01: після 60 сторінок (1200 записів)
# знайдено лише **10 із 87** наших хакатонів. Тобто перескрап із списку
# не оновив би 77 рядків.
#
# Сторінка хакатону при цьому має структуровані дані schema.org:
#   <script type="application/ld+json"> {"@type": ["Event","Hackathon"],
#       "startDate": "2026-05-21T05:00:00.000-04:00",
#       "endDate":   "2026-05-26T00:00:00.000-04:00", ...}
# Це є на КОЖНІЙ сторінці (перевірено на вибірці 20/20).
_ISO_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:T\d{2}:\d{2}.*)?$")


def iso_date(value) -> str | None:
    """`YYYY-MM-DD` зі структурованої ISO-дати або `None`.

    **НІКОЛИ не ріже довільний рядок `[:10]`** — урок F6: саме так у базу
    потрапило сміття `'Apr 05 - 0'`. Тут значення має бути цілим
    ISO-8601 (`2026-05-21T05:00:00.000-04:00` або `2026-05-21`), пройти
    синтаксичну перевірку **і** бути реальною датою (`strptime` ловить
    `2026-13-01`). Інакше — чесний `None`.
    """
    if not value or not isinstance(value, str):
        return None
    match = _ISO_DATE_RE.match(value.strip())
    if not match:
        return None
    candidate = match.group(1)
    try:
        datetime.strptime(candidate, "%Y-%m-%d")
    except ValueError:
        return None
    return candidate


def dates_from_json_ld(soup) -> dict:
    """`{"start", "end", "ok"}` зі структурованих даних schema.org на сторінці.

    Формат результату такий самий, як у `parse_submission_period_detailed`, —
    щоб виклик міг просто підмінити інше джерело. `ok=True` лише коли
    вдалося дістати ХОЧА Б ОДНУ дату; якщо JSON-LD немає або він без дат —
    `ok=False` (тоді викликавці лишають попереднє рішення).
    """
    for block in soup.select('script[type="application/ld+json"]'):
        try:
            data = json.loads(block.string or "")
        except (ValueError, TypeError):
            continue
        items = data if isinstance(data, list) else [data]
        for item in items:
            if not isinstance(item, dict):
                continue
            if "Event" not in str(item.get("@type", "")):
                continue
            start = iso_date(item.get("startDate"))
            end = iso_date(item.get("endDate"))
            if start or end:
                return {"start": start, "end": end, "ok": True}
    return {"start": None, "end": None, "ok": False}
