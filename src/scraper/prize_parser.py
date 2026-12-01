"""Парс призових фондів Devpost у число + валюта (етап 19 PLAN_64).

Навіщо: `prize_total` у базі був текстом-заглушкою `'Unknown'` (87/87, факт F7),
а `prize_numeric` у ознаках рахувався з цього тексту — тобто «призовий фонд»
для моделі був 0 у всіх рядках. Тепер:

    raw-текст  -> `hackathons.prize_total`   (NULL, якщо невідомо)
    число      -> `hackathons.prize_amount`  (NULL, якщо не вдалося зрозуміти)
    валюта     -> `hackathons.prize_currency` (USD/EUR/UAH/… або NULL)

Головне правило: **невідомо ≠ нуль**. Жодних конвертацій і «фактичних»
курсів — лише числове значення і валюта окремо; конверсію, якщо вона коли-небудь
потрібна, робимо свідомо в окремому місці з відомим курсом.

Підтримувані формати:

    "$10,000"                -> {"amount": 10000, "currency": "USD"}
    "$1,000,000 in prizes"   -> {"amount": 1000000, "currency": "USD"}
    "€25,000"                -> {"amount": 25000,  "currency": "EUR"}
    "₴100 000"               -> {"amount": 100000, "currency": "UAH"}
    "USD 5,000" / "5000 USD" -> {"amount": 5000,   "currency": "USD"}
    "1.5M" / "5k"            -> {"amount": 1500000 / 5000, "currency": None}
    "Unknown" / "" / "TBD"   -> {"amount": None,   "currency": None}
"""
import re

# Символи і коди валют. Код шукаємо як окреме слово, щоб не зачепити "usdness".
_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "₴": "UAH", "₽": "RUB", "¥": "JPY"}
_CODES = ("USD", "EUR", "UAH", "GBP", "RUB", "INR", "JPY", "CAD", "AUD", "CHF")

# Число з можливими роздільниками та суфіксом масштабу: 10,000 / 1.5M / 5k / 1 000 000
# Окрема альтернатива для європейського десяткового роздільника: 10,5
_NUMBER_RE = re.compile(
    r"(?P<num>\d{1,3}(?:[ ,'\u00a0]\d{3})+(?:\.\d+)?|\d+,\d{1,2}|\d+(?:\.\d+)?)\s*"
    r"(?P<suffix>[kKmMbBnN])?(?![\w])"
)

_UNKNOWN_VALUES = {"", "unknown", "n/a", "na", "tbd", "-", "none", "not specified"}


def _scale(suffix: str | None) -> int:
    if not suffix:
        return 1
    return {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000, "n": 1}.get(suffix.lower(), 1)


def _to_number(raw_num: str) -> float | None:
    text = raw_num.replace(" ", "").replace("\u00a0", "").replace("'", "")
    # "10,000" / "1,000,000" — коми як тисячі; "10.5" — десятковий крапка
    if "," in text and "." in text:
        text = text.replace(",", "")       # 1,000.50 -> 1000.50
    elif "," in text:
        parts = text.split(",")
        # Тисячі лише тоді, коли КОЖНА група після першої рівно 3 цифри:
        # "1,000,000" -> тисячі, а "10,5" -> європейський десятковий
        if parts[0].isdigit() and all(len(p) == 3 for p in parts[1:]):
            text = "".join(parts)
        else:
            text = text.replace(",", ".")  # 10,5 -> 10.5
    try:
        return float(text)
    except ValueError:
        return None


def parse_prize(raw) -> dict:
    """Повертає `{"amount": float|None, "currency": str|None}`.

    Ніколи не вигадує значення: невідоме або незрозуміле -> None (чесний NULL).
    """
    if raw is None:
        return {"amount": None, "currency": None}
    if not isinstance(raw, str):
        return {"amount": None, "currency": None}

    text = " ".join(raw.strip().split())
    if text.lower() in _UNKNOWN_VALUES:
        return {"amount": None, "currency": None}

    # Валюта
    currency = None
    for symbol, code in _SYMBOLS.items():
        if symbol in text:
            currency = code
            break
    if currency is None:
        upper = text.upper()
        for code in _CODES:
            if re.search(rf"\b{code}\b", upper):
                currency = code
                break

    # Число (перше, що схоже на гроші)
    match = _NUMBER_RE.search(text)
    if not match:
        return {"amount": None, "currency": None}

    value = _to_number(match.group("num"))
    if value is None:
        return {"amount": None, "currency": None}

    value *= _scale(match.group("suffix"))
    if value <= 0:
        return {"amount": None, "currency": None}

    # Цілі числа зберігаємо як int (10000.0 -> 10000)
    return {"amount": int(value) if float(value).is_integer() else value, "currency": currency}
