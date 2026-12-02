"""Перевірки якості даних — ЄДИНЕ джерело правди для тесту і для звіту (етап 26).

Чому окремий модуль, а не асерт у тесті: та сама функція має працювати в
ДВОХ місцях:

  1. `tests/integrity/test_data_quality.py` — ловить регресію в CI/гейті;
  2. `run_full_ingestion()` наприкінці — пише `data/reports/data_quality.json`
     після КОЖНОГО скрейпу, бо саме скрейп і вносить нові рядки.

Якщо б перевірки жили лише в тесті, скрейп міг би тихо записати сміття, а
тест побачив би його лише наступного разу. Якщо б жили лише у звіті — їх
ніхто б не читав. Разом: **кожен новий дефект парсера = новий асерт** (це і
є feedback loop для даних), і той самий асерт бачить одразу й гейт, і звіт.

Філософія перевірок — «відсутнє ≠ нуль» (етапи 19/24): ми не перевіряємо,
що значення правильне (ми не знаємо, яке «правильне»), а що воно **не
суперечить сам собі**: дата або ISO, або чесний NULL; ціна або число, або
чесний NULL; жодного рядка, який виглядає як наслідок старого зрізу рядка.
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

# ISO-дата: саме так, як вимагає контракт (`docs/DATA_CONTRACT.md`, §1).
# Окрема змінна з патерном (а не лише `re.compile`), бо той самий рядок
# йде ще й у SQL `regexp_matches` — одне джерело для обох.
_ISO_PATTERN = r"^\d{4}-\d{2}-\d{2}$"
_ISO_DATE = re.compile(_ISO_PATTERN)

# Допустимі значення `award_type` — дублює перелік з етапа 20
AWARD_TYPES = ("grand", "track", "participation", "none")

# Діапазон частки позитивів (`grand`+`track`). Нижня межа ловить «жодного
# позитиву» (селектор зламався і не бачить переможців), верхня — «все є
# позитивом» (селектор інвертувався). Поточне значення ~9.5%; запас
# великий, щоб не ловити нормальний дрейф, але достатній для катастрофи.
POSITIVES_MIN_RATE = 0.01
POSITIVES_MAX_RATE = 0.50

# «1 non-cash prize» / «4 non-cash prizes» — це КІЛЬКІСТЬ призів, а не сума.
# `parse_prize` свідомо повертає для них None (етап 24), тому без цього
# патерна такі рядки вважались би дефектом.
_NON_CASH_COUNT = re.compile(r"^\d+\s*non-cash\s+prizes?$", re.IGNORECASE)

# Наявність ВАЛЮТИ в тексті = це грошовий вираз, і тоді `amount` може бути
# NULL не через незрозумілість, а через правила етапа 19: `parse_prize`
# свідомо повертає None для нуля (`"$0.00 — це не «нуль призів», а
# відсутність сенсу"`). У виробничій базі так і є: 2 хакатони з
# `prize_total = '$ 0 in cash'` — валідне «готівкових призів немає»,
# а не сміття. Без цього патерна перевірка хибно спрацювала б саме на них.
_CURRENCY_HINT = re.compile(
    r"[$€£¥₴₹]|\b(?:USD|EUR|UAH|GBP|INR|JPY|CAD|AUD|CHF|RUB)\b",
    re.IGNORECASE,
)

REPORT_PATH = Path("data/reports/data_quality.json")


def _check(name: str, ok: bool, expected: str, actual, detail: str = "") -> dict:
    return {"name": name, "ok": bool(ok), "expected": expected,
            "actual": actual, "detail": detail}


def check_data_quality(con) -> dict:
    """Виконує всі перевірки над відкритим з'єднанням DuckDB.

    Повертає `{"ok": bool, "checked_at": ..., "checks": [...], "failed": [...]}`.
    НІКОЛИ не кидає виключення на відсутній таблиці — відсутність таблиці
    теж дефект, і він має потрапити у звіт, а не обірвати скрейп.
    """
    from src.scraper.prize_parser import parse_prize

    checks = []

    def q(sql, params=()):
        try:
            return con.execute(sql, params).fetchone()[0]
        except Exception as e:  # відсутня колонка/таблиця — теж дефект
            return f"ERROR: {type(e).__name__}: {e}"

    # ── 1. Дати: ISO або NULL. Жодного «Apr 05 - 0» (факт F6) ──────────
    for col in ("start_date", "end_date"):
        bad = q(
            f"""SELECT COUNT(*) FROM hackathons
                WHERE {col} IS NOT NULL AND NOT regexp_matches({col}, ?)""",
            [_ISO_PATTERN],
        )
        checks.append(_check(
            f"{col} ISO або NULL", bad == 0, "0 не-ISO значень", bad,
            "сміття від зрізу рядка — факт F6; парсер: src/scraper/period_parser.py",
        ))

    # ── 2. Призовий фонд: NULL або число ────────────────────────────────
    # `prize_total` — raw-текст, `prize_amount` — число (етап 19). Правило:
    # або немає нічого (NULL), або число знято, або текст однозначно
    # каже «грошей немає» («N non-cash prizes»). Усе інше = незрозумілий
    # текст, який ми не вміємо перетворити на ознаку.
    rows = con.execute(
        "SELECT prize_total, prize_amount FROM hackathons"
    ).fetchall()
    bad_prize = []
    for raw, amount in rows:
        if raw is None:
            continue                      # чесний NULL
        if amount is not None:
            continue                      # число знято
        text = str(raw).strip()
        if not text or _NON_CASH_COUNT.match(text):
            continue                      # порожнє або явна кількість без грошей
        if _CURRENCY_HINT.search(text):
            continue                      # грошовий вираз (сума може бути 0 -> None)
        # інше: спробуємо наш власний парсер — якщо він дає число, теж ок
        if parse_prize(text)["amount"] is not None:
            continue
        bad_prize.append(text)
    checks.append(_check(
        "prize_total NULL або число", not bad_prize,
        "0 незрозумілих значень", len(bad_prize),
        f"приклади: {bad_prize[:3]}",
    ))

    # ── 3. award_type заповнений у 100% рядків ─────────────────────────
    total_projects = q("SELECT COUNT(*) FROM projects")
    null_award = q("SELECT COUNT(*) FROM projects WHERE award_type IS NULL")
    unknown_award = q(
        f"""SELECT COUNT(*) FROM projects
            WHERE award_type IS NOT NULL
              AND award_type NOT IN ({",".join("?" * len(AWARD_TYPES))})""",
        list(AWARD_TYPES),
    )
    checks.append(_check(
        "award_type заповнений (100%)",
        null_award == 0 and unknown_award == 0,
        "0 NULL і 0 невідомих значень",
        f"NULL={null_award}, невідомих={unknown_award}",
        f"допустимі: {AWARD_TYPES} (етап 20)",
    ))

    # ── 4. Покриття features = 100% проєктів ───────────────────────────
    features_rows = q("SELECT COUNT(*) FROM features")
    orphans = q(
        """SELECT COUNT(*) FROM projects p
           LEFT JOIN features f ON f.project_id = p.id
           WHERE f.project_id IS NULL"""
    )
    stale = q(
        """SELECT COUNT(*) FROM features f
           LEFT JOIN projects p ON p.id = f.project_id
           WHERE p.id IS NULL"""
    )
    coverage_ok = (features_rows == total_projects) and orphans == 0 and stale == 0
    checks.append(_check(
        "features = 100% проєктів", coverage_ok,
        f"features {features_rows} == проєктів {total_projects} і 0 сиріт",
        f"features={features_rows}, без ознак={orphans}, сиріт={stale}",
        "F5/F24: feature-store не має бути «замороженим»",
    ))

    # ── 5. Розкид міток у діапазоні ────────────────────────────────────
    positives = q(
        f"""SELECT COUNT(*) FROM projects
            WHERE award_type IN ('grand', 'track')"""
    )
    # `q()` повертає РЯДОК помилки, якщо запит не спрацював — тоді ділення
    # кинуло б TypeError, і звіт обірвався б замість того, щоб показати
    # саму помилку. Тому: не-ціле -> rate=0.0 -> діапазон не пройде -> чесний
    # провал перевірки.
    if isinstance(total_projects, int) and total_projects > 0 and isinstance(positives, int):
        rate = positives / total_projects
    else:
        rate = 0.0
    in_range = POSITIVES_MIN_RATE <= rate <= POSITIVES_MAX_RATE
    checks.append(_check(
        "частка позитивів у діапазоні", in_range,
        f"{POSITIVES_MIN_RATE:.0%} … {POSITIVES_MAX_RATE:.0%}",
        f"{rate:.2%} ({positives}/{total_projects})",
        "нижня межа ловить «жодного позитиву», верхня — «все позитив»",
    ))

    # ── 6. Жодного дубля project_url ───────────────────────────────────
    dup_urls = q(
        """SELECT COUNT(*) FROM (
               SELECT project_url FROM projects
               WHERE project_url IS NOT NULL AND project_url <> ''
               GROUP BY project_url HAVING COUNT(*) > 1
           )"""
    )
    dup_ids = q("SELECT COUNT(*) FROM (SELECT id FROM projects GROUP BY id HAVING COUNT(*) > 1)")
    checks.append(_check(
        "немає дублікатів project_url", dup_urls == 0 and dup_ids == 0,
        "0 дублікатів",
        f"url={dup_urls}, id={dup_ids}",
        "етап 21: нормалізація URL перед ключем — дубль = порушення ідемпотентності",
    ))

    failed = [c for c in checks if not c["ok"]]
    return {
        "ok": not failed,
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checks": checks,
        "failed": [c["name"] for c in failed],
    }


def write_report(result: dict, path: Path | str = REPORT_PATH) -> str:
    """Пише звіт JSON; створює каталог; повертає шлях."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(p)


def run_and_write_report(path: Path | str = REPORT_PATH) -> dict:
    """Виконує перевірки над виробничою БД і пише звіт.

    ВИКЛИКАЄТЬСЯ з `run_full_ingestion` наприкінці (етап 26): скрейп і є
    джерелом нових рядків, тому звіт має генеруватись саме після нього.
    Ніколи не кидає виключення — невдача читання теж потрапляє у звіт.
    """
    import duckdb

    from config.settings import DB_PATH

    try:
        con = duckdb.connect(str(DB_PATH), read_only=True)
    except Exception as e:
        # Наприклад, пулю вже відкрите write-з'єднання в цьому процесі
        from src.db import get_connection

        try:
            con = get_connection()
        except Exception as e2:
            result = {"ok": False, "checked_at": datetime.now(timezone.utc).isoformat(),
                      "checks": [], "failed": [f"не вдалося відкрити БД: {e2}"],
                      "error": f"{type(e).__name__}: {e}"}
            write_report(result, path)
            return result
    try:
        result = check_data_quality(con)
    finally:
        try:
            con.close()
        except Exception:
            pass
    write_report(result, path)
    return result
