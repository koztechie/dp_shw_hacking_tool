"""Політика планового перенавчання (етап 36 PLAN_64, крок ①).

**Навіщо окремий модуль, а не `if` у маршруті:** політика — це правило
(«N фактів АБО D днів»), яке має бути **читабельним, документованим і
тестованим без HTTP і без БД**. Якщо воно житиме в маршруті, його
неможливо перевірити окремо — і воно неминуче розійдеться з тим, що
показує UI.

**Чому взагалі потрібен цей крок:** до етапа 36 система вчилась лише
тоді, коли з'являлись НОВІ ХАКАТОНИ (`current_count > last_count`).
Але `feedback` — фактичні результати прогнозів — **враховувався взагалі
ніде**. Тобто система могла накопичити десятки «програв/виграв» і не
перенавчитись: вона не вчилась з реальних результатів, а з моків
(саме цього уникає антикрихкість етапа).

Два незалежні тригери, обидва обов'язкові:

    N нових фактів   швидкий зворотний зв'язок: назбирались дані ->
                     час оновити модель, навіть якщо хакатонів не додалось
    D днів           часовий гард: якщо фактів мало (тихо), але модель
                     старіє за місяць — все одно перенавчаємо, бо
                     розподіл даних зсувається (етап 33 виміряв:
                     win rate у часі 23% -> 3%)
"""
import contextlib
import json
import time
from pathlib import Path

# Порог «достатньо нових фактів». Обраний так, щоб один типовий
# цикл збору зворотного зв'язку (декілька десятків прогнозів) його
# перевищував, а випадковий один-два — ні.
FEEDBACK_THRESHOLD = 10

# Днів з моменту останнього тренування. 14 — половина місяця: частіше
# перенавчання марнує ресурс (кожне — хвилини CPU), рідше — модель
# відстає від даних.
RETRAIN_DAYS = 14

# Ім'я файлу, у якому `run_ml_pipeline` пише мітку часу останнього
# тренування (він уже існує — не винаходимо другий).
LAST_TRAIN_TIME_FILE = "last_train_time.txt"

# Нових хакатонів, після яких варто перенавчити. Це ПЕРВІСНИЙ тригер,
# що існував до етапа 36 («з'явились нові дані»). Залишений, бо він
# відповідає на інше питання, ніж feedback: нові ХАКАТОНИ дають нові
# ОЗНАКИ, а feedback — нові МІТКИ.
NEW_HACKATHONS_THRESHOLD = 20


def read_last_train_epoch(models_dir) -> float | None:
    """Мітка часу останнього тренування (epoch seconds) або None.

    `None` — означає «невідомо» (файлу немає: свіжий клон, CI, або
    тренування робились до етапа). Це НЕ те саме, що «ніколи не
    тренувались»: `has_model` відповідає на окреме питання.
    """
    path = Path(models_dir) / LAST_TRAIN_TIME_FILE
    if not path.exists():
        return None
    try:
        return float(path.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        return None


def count_new_feedback(models_dir, now: float | None = None) -> tuple[int, float | None]:
    """Скільки фактів `feedback` з'явилось ПІСЛЯ останнього тренування.

    Повертає `(кількість, days_since_train)`.

    **Чому `days_since_train` може бути None:** якщо мітки часу немає,
    ми не можемо відокремити «нові» факти від «старих» — і тоді
    рахуємо ВСІ (бо жоден з них не потрапив у навчання). Приховувати
    цю невизначеність було б хибним: краще чесно повернути None.
    """
    now = time.time() if now is None else now
    last = read_last_train_epoch(models_dir)

    try:
        # `get_connection()` з src.db, а НЕ `duckdb.connect(DB_PATH)`:
        # `DB_PATH` — це імпорт ЗНАЧЕННЯ на момент імпорту модуля, і він
        # НЕ пов'язаний з `SETTINGS.db_path` (який перемикають тести).
        # Через такий самий розрив етап 31 читав виробничу БД там, де
        # мав читати тестову. Пул поважає `SETTINGS` — і це єдиний шлях,
        # який бачить той самий файл, що й решта запитів у маршруті.
        from src.db import get_connection

        con = get_connection(read_only=True)
        try:
            if last is None:
                # Мітки немає -> жоден факт не може бути «старим»
                n = con.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
            else:
                # DuckDB порівнює TIMESTAMP із epoch-секундами через
                # to_timestamp(); `created_at` — TIMESTAMP.
                n = con.execute(
                    "SELECT COUNT(*) FROM feedback "
                    "WHERE created_at > to_timestamp(?)", [last]
                ).fetchone()[0]
        finally:
            with contextlib.suppress(Exception):
                con.close()
    except Exception:
        # БД зайнята/немає таблиці — це НЕ «фактів немає».
        # Повертаємо -1, щоб політика НЕ приймала рішення на підставі
        # невідомості (тихо сказати «0 фактів» = хибне «здоров'я»).
        return -1, None

    days = None if last is None else max(0.0, (now - last) / 86400.0)
    return int(n), days


def assess_readiness(*, has_model: bool, new_feedback: int,
                     days_since_train: float | None,
                     drift: bool = False,
                     new_hackathons: int = 0) -> dict:
    """Чи є готовність до перенавчання (етап 36, крок ①).

    Повертає:
        ready       чи варто перенавчати
        reasons     перелік спрацювалих тригерів (для UI/логу)
        thresholds  використані пороги (щоб UI міг показати «10/14»)
        facts       виміряні факти

    **Чесність:** `new_feedback < 0` означає «не вдалося виміряти» — у
    такому разі жоден feedback-тригер НЕ спрацьовує (ми не вигадуємо
    «0 фактів»), а рішення може прийти лише від інших тригерів.
    """
    reasons = []

    if not has_model:
        reasons.append("моделі немає — потрібне первинне навчання")

    measurable = new_feedback >= 0
    if measurable and new_feedback >= FEEDBACK_THRESHOLD:
        reasons.append(
            f"назбиралось {new_feedback} нових фактів feedback "
            f"(поріг {FEEDBACK_THRESHOLD})"
        )

    if days_since_train is not None and days_since_train >= RETRAIN_DAYS:
        reasons.append(
            f"минуло {days_since_train:.0f} днів з моменту тренування "
            f"(поріг {RETRAIN_DAYS})"
        )

    if drift:
        reasons.append("виявлено дрейф даних (PSI перевищує поріг)")

    if new_hackathons >= NEW_HACKATHONS_THRESHOLD:
        reasons.append(
            f"додалось {new_hackathons} нових хакатонів "
            f"(поріг {NEW_HACKATHONS_THRESHOLD})"
        )

    return {
        "ready": bool(reasons),
        "reasons": reasons,
        "thresholds": {
            "feedback": FEEDBACK_THRESHOLD,
            "days": RETRAIN_DAYS,
        },
        "facts": {
            "has_model": bool(has_model),
            "new_feedback": int(new_feedback),
            "feedback_measurable": measurable,
            "days_since_train": None if days_since_train is None
                                else round(float(days_since_train), 2),
            "drift": bool(drift),
            "new_hackathons": int(new_hackathons),
        },
    }


def format_readiness(readiness: dict) -> str:
    """Одне речення для UI/логу — щоб не друкувати JSON користувачу."""
    if readiness["ready"]:
        return "✅ Є готовність до перенавчання: " + "; ".join(readiness["reasons"])
    return (
        "Немає потреби в перенавчанні: "
        f"фактів {readiness['facts']['new_feedback']} "
        f"(поріг {readiness['thresholds']['feedback']}), "
        f"днів {readiness['facts']['days_since_train']} "
        f"(поріг {readiness['thresholds']['days']})"
    )
