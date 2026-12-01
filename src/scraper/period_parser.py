"""Парсер періоду подачі заявок Devpost (етап 12 PLAN_64).

Чому окремий модуль: раніше `orchestrator.py` різав рядок `[:10]` / `[-10:]`,
через що в базу потрапляло сміття виду `start_date='Apr 05 - 0'`,
`end_date='- 06, 2024'` (перевірено на реальних 87 рядках, факт F6).
Зламана дата = зламана ознака `days_before_deadline` = отруєний прогноз.

Підтримувані формати (у тому, що реально віддає Devpost API і тестові фікстури):

    "Apr 05 - Jun 06, 2024"      -> ("2024-04-05", "2024-06-06")
    "Dec 20 - Jan 05, 2025"      -> ("2024-12-20", "2025-01-05")  # перехід року
    "2026-07-10 to 2026-07-11"   -> ("2026-07-10", "2026-07-11")
    "Jan 15, 2024"               -> ("2024-01-15", None)
    "" / None / мусор            -> (None, None)   <- чесний NULL, а не рядок-сміття

Правило: ніколи не повертати частину вихідного рядка — або ISO-дата, або None.
"""
import re
from datetime import date

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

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


def parse_submission_period(raw) -> tuple[str | None, str | None]:
    """Повертає `(start_iso, end_iso)`; невідоме формат -> `(None, None)`."""
    if not raw or not isinstance(raw, str):
        return None, None

    text = " ".join(raw.strip().split())
    if not text:
        return None, None

    m = _ISO_RANGE_RE.match(text)
    if m:
        return m.group("start"), m.group("end")

    m = _ISO_ONE_RE.match(text)
    if m:
        return m.group("start"), m.group("start")

    m = _RANGE_RE.match(text)
    if m:
        s_month = _month_num(m.group("s_mon"))
        e_month = _month_num(m.group("e_mon"))
        if not s_month or not e_month:
            return None, None
        year = int(m.group("year"))
        start = _iso(year, s_month, int(m.group("s_day")))
        end = _iso(year, e_month, int(m.group("e_day")))
        if not start or not end:
            # Один із кінців невалідний ("Apr 31") -> період невідомий у цілому,
            # а не «половинка діапазону» (чесність важливіша за частковість)
            return None, None
        if end < start:
            # Перехід року: "Dec 20 - Jan 05, 2025" -> початок у 2024
            start = _iso(year - 1, s_month, int(m.group("s_day")))
        return start, end

    m = _SINGLE_RE.match(text)
    if m:
        month = _month_num(m.group("mon"))
        if not month:
            return None, None
        one = _iso(int(m.group("year")), month, int(m.group("day")))
        return one, one

    return None, None
