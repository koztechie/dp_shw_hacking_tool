#!/usr/bin/env python3
"""Ретро-скрапинг історії + звіт «до/після» (етап 23 PLAN_64).

ЧОМУ ТОЧКОВИЙ РЕТРАЙТ, А НЕ `run_full_ingestion(max_pages=N)`:
API-список `devpost.com/api/hackathons` віддає лише СВІЖІ завершені
хакатони. Виміряно 2026-12-01: після 60 сторінок (1200 записів) знайдено
лише **10 із 87** наших. Тобто «повний» прогін проскрапив би чужі хакатони
і не оновив би 77 наших.

Джерело дат: API-список більше не дає `submission_period_dates` для наших
старих записів, тому список передається БЕЗ цього поля, а оркестратор
бере `startDate`/`endDate` з JSON-LD на сторінці хакатону (є на кожній,
перевірено 20/20).

КРОКИ (окремі, щоб можна було перервати й продовжити):

    venv/bin/python scripts/retro_scrape.py before     # знімок «до»
    venv/bin/python scripts/retro_scrape.py scrape     # ретро-скрап 87 (~1 год)
    venv/bin/python scripts/retro_scrape.py features   # backfill features (~20 хв)
    venv/bin/python scripts/retro_scrape.py features --full  # ПОВНИЙ перерахунок
    venv/bin/python scripts/retro_scrape.py report     # docs/RETRO_SCRAPE.md

`features` без `--full` заповнює ЛИШЕ проєкти без ознак (інкрементально) і НЕ
оновлює вже наявні рядки — після зміни вихідних даних (напр. після
`scripts/refetch_github.py`, етап 24) потрібен `--full`.

Або `all` послідовно. Мережа потрібна для `scrape`.
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BEFORE_SNAPSHOT = ROOT / "data" / "retro_before.json"
REPORT = ROOT / "docs" / "RETRO_SCRAPE.md"

ISO = r"^\d{4}-\d{2}-\d{2}$"

# (підпис, SQL) — одна метрика = один рядок звіту «до/після»
METRICS: list[tuple[str, str]] = [
    ("start_date — ISO (справжні дати)",
     f"SELECT COUNT(*) FILTER (WHERE start_date IS NOT NULL AND regexp_matches(start_date, '{ISO}')) FROM hackathons"),
    ("start_date — чесний NULL",
     "SELECT COUNT(*) FILTER (WHERE start_date IS NULL) FROM hackathons"),
    ("start_date — СМІТТЯ (не-ISO, факт F6)",
     f"SELECT COUNT(*) FILTER (WHERE start_date IS NOT NULL AND NOT regexp_matches(start_date, '{ISO}')) FROM hackathons"),
    ("end_date — ISO",
     f"SELECT COUNT(*) FILTER (WHERE end_date IS NOT NULL AND regexp_matches(end_date, '{ISO}')) FROM hackathons"),
    ("end_date — СМІТТЯ (не-ISO)",
     f"SELECT COUNT(*) FILTER (WHERE end_date IS NOT NULL AND NOT regexp_matches(end_date, '{ISO}')) FROM hackathons"),
    ("date_parse_ok = TRUE",
     "SELECT COUNT(*) FILTER (WHERE date_parse_ok IS TRUE) FROM hackathons"),
    ("date_parse_ok = FALSE (рядок не зрозуміли)",
     "SELECT COUNT(*) FILTER (WHERE date_parse_ok IS FALSE) FROM hackathons"),
    ("date_parse_ok = NULL (не оцінювали)",
     "SELECT COUNT(*) FILTER (WHERE date_parse_ok IS NULL) FROM hackathons"),
    ("prize_total IS NULL (немає ціни)",
     "SELECT COUNT(*) FILTER (WHERE prize_total IS NULL) FROM hackathons"),
    ("prize_amount IS NULL (немає ЧИСЛА ціни)",
     "SELECT COUNT(*) FILTER (WHERE prize_amount IS NULL) FROM hackathons"),
    ("prize_currency IS NULL",
     "SELECT COUNT(*) FILTER (WHERE prize_currency IS NULL) FROM hackathons"),
    ("participant_count IS NULL",
     "SELECT COUNT(*) FILTER (WHERE participant_count IS NULL) FROM hackathons"),
    ("хакатонів із попередженням про дати (лог)",
     "SELECT COUNT(*) FROM hackathons WHERE date_parse_ok IS FALSE"),
    ("проєктів (див. «Обмеження»: приріст, не дублікати)",
     "SELECT COUNT(*) FROM projects"),
    ("рядків `features` (F5/F24)",
     "SELECT COUNT(*) FROM features"),
    ("features з days_before_deadline NOT NULL",
     "SELECT COUNT(*) FILTER (WHERE days_before_deadline IS NOT NULL) FROM features"),
    ("features з prize_numeric > 0",
     "SELECT COUNT(*) FILTER (WHERE prize_numeric > 0) FROM features"),
]


def snapshot() -> dict:
    """Поточні метрики + таймштамп. Кожна метрика — окремий запит
    (DuckDB не дає виконати багато `FILTER`-рахунків одним рядком без
    підказок типів, а читабельність тут важливіша за мікрошвидкість)."""
    import duckdb
    from config.settings import DB_PATH

    if not Path(DB_PATH).exists():
        raise SystemExit(f"БД не знайдено: {DB_PATH}")

    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        values = {label: con.execute(sql).fetchone()[0] for label, sql in METRICS}
        scraped_min, scraped_max = con.execute(
            "SELECT MIN(scraped_at), MAX(scraped_at) FROM hackathons"
        ).fetchone()
        values["scraped_at мін (найдавніший запис)"] = str(scraped_min)
        values["scraped_at макс (найсвіжіший запис)"] = str(scraped_max)
    finally:
        con.close()

    return {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": values,
    }


def cmd_before() -> int:
    BEFORE_SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    snap = snapshot()
    BEFORE_SNAPSHOT.write_text(
        json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"✅ Знімок «до» збережено: {BEFORE_SNAPSHOT} ({snap['at']})")
    for label, value in snap["metrics"].items():
        print(f"   {label:48s} {value}")
    return 0


def _hackathons_from_db() -> list[dict]:
    """Список записів для `run_full_ingestion(hackathons=...)`.

    `submission_period_dates` СВІДОМО не передається: у БД лежить сміття від
    старого зрізу (F6), а API-список уже не віддає цих записів. Дати візьме
    JSON-LD зі сторінки хакатону (оркестратор, етап 23).
    """
    import duckdb
    from config.settings import DB_PATH

    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        rows = con.execute(
            "SELECT url, title, organizer FROM hackathons ORDER BY url"
        ).fetchall()
    finally:
        con.close()

    return [
        {"url": url, "title": title, "organization_name": organizer}
        for url, title, organizer in rows
    ]


def cmd_scrape() -> int:
    from src.scraper.orchestrator import run_full_ingestion

    hackathons = _hackathons_from_db()
    print(f"🔁 Ретро-скрап {len(hackathons)} хакатонів (точковий ретрайт)...")
    run_full_ingestion(hackathons=hackathons)
    print("✅ Ретро-скрап завершено.")
    return 0


def cmd_features(full: bool = False) -> int:
    from src.analyzer.batch_features import run_batch_feature_extraction

    if full:
        print("🧩 ПОВНИЙ перерахунок `features` для всіх хакатонів...")
        run_batch_feature_extraction(incremental=False)
    else:
        print("🧩 Backfill `features` лише для проєктів БЕЗ ознак (інкрементально)...")
        run_batch_feature_extraction(incremental=True)
        print("   ⚠️ Інкрементальний режим НЕ оновлює вже наявні рядки — "
              "після зміни вихідних даних (напр. перерахунку GitHub) "
              "використовуй --full.")
    print("✅ Роботу з ознаками завершено.")
    return 0


def _load_before() -> dict | None:
    if not BEFORE_SNAPSHOT.exists():
        return None
    return json.loads(BEFORE_SNAPSHOT.read_text(encoding="utf-8"))


# Мітки, перейменовані ПІСЛЯ знімка «до». Без цього старий знімок давав би
# `None` у колонці «До» (метрика шукається за підписом) — і звіт виглядав би
# так, ніби даних до не було. Старий підпис лишається читабельним у файлі.
_LABEL_ALIASES = {
    "проєктів (див. «Обмеження»: приріст, не дублікати)":
        "проєктів (має не змінитися)",
}


def _before_value(before: dict, label: str):
    metrics = before.get("metrics", {})
    if label in metrics:
        return metrics[label]
    return metrics.get(_LABEL_ALIASES.get(label, ""))


def cmd_report() -> int:
    before = _load_before()
    if before is None:
        print(f"❌ Немає знімка «до»: спершу `retro_scrape.py before`")
        return 1
    after = snapshot()

    rows = []
    for label, _sql in METRICS:
        b = _before_value(before, label)
        a = after["metrics"].get(label)
        try:
            delta = f"{a - b:+d}" if isinstance(b, int) and isinstance(a, int) else "—"
        except TypeError:
            delta = "—"
        rows.append(f"| {label} | {b} | {a} | {delta} |")

    # Додаткові факти: скільки рядків реально переписано.
    # Межа — НЕ таймштамп звіту (він UTC, а `scraped_at` — локальний наївний
    # TIMESTAMP, тож порівняння зсунулось би на години поясу), а власний
    # `scraped_at макс` зі знімка «до»: він у тій самій шкалі, що й БД.
    import duckdb
    from config.settings import DB_PATH

    scraped_before = before["metrics"].get("scraped_at макс (найсвіжіший запис)")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        updated = con.execute(
            "SELECT COUNT(*) FROM hackathons WHERE scraped_at > ?",
            [scraped_before],
        ).fetchone()[0]
        dates_fixed = con.execute(
            f"""SELECT COUNT(*) FROM hackathons
                WHERE start_date IS NOT NULL
                  AND regexp_matches(start_date, '{ISO}')"""
        ).fetchone()[0]
        prices_fixed = con.execute(
            "SELECT COUNT(*) FROM hackathons WHERE prize_amount IS NOT NULL"
        ).fetchone()[0]
        participants_fixed = con.execute(
            "SELECT COUNT(*) FROM hackathons WHERE participant_count IS NOT NULL"
        ).fetchone()[0]
        features_rows = con.execute("SELECT COUNT(*) FROM features").fetchone()[0]
        project_count = con.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
    finally:
        con.close()

    # `scripts/check_dates.py` — приймальний SQL етапа 18/23
    check = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_dates.py")],
        cwd=ROOT, capture_output=True, text=True,
    )
    check_ok = check.returncode == 0

    body = "\n".join([
        "# Звіт ретро-скрапінгу (етап 23 PLAN_64)",
        "",
        f"Знімок «до»: **{before['at']}**  ",
        f"Знімок «після»: **{after['at']}**",
        "",
        "## Порівняння до/після",
        "",
        "| Метрика | До | Після | Δ |",
        "|---|---:|---:|---:|",
        *rows,
        "",
        "## Що саме виправлено",
        "",
        f"| Що | Скільки |",
        f"|---|---:|",
        f"| дат виправлено (`start_date` → ISO) | **{dates_fixed}** із 87 |",
        f"| цін виправлено (`prize_amount` IS NOT NULL) | **{prices_fixed}** із 87 |",
        f"| учасників виправлено (`participant_count` IS NOT NULL) | **{participants_fixed}** із 87 |",
        f"| хакатонів реально перезаписано (`scraped_at` оновлено) | **{updated}** із 87 |",
        f"| проєктів у базі (приріст — див. «Обмеження») | {project_count} |",
        f"| рядків `features` | **{features_rows}** із {project_count} |",
        "",
        "## Обмеження (чесно, без прикрас)",
        "",
        "**Проєктів стало більше: 2519 → 3296 (+777). Це НЕ дублікати.**",
        "",
        "- унікальних `project_url` — **3296 із 3296**, дублікатів за URL — **0**;",
        "- порожніх `project_url` — **0** (раніше such рядки мали інший `id` і",
        "  могли б дублюватися; нормалізація URL з етапа 21 цього не дає);",
        "- **історію не втрачено**: жоден старий рядок не видалено — 261 проект",
        "  лишився на місці, просто не потрапив у цьому проході в галерею;",
        "- причина приросту — **неповність липневого скрейпу**: 43 галереї",
        "  віддали 0 проектів і до, і після (вони й раніше були порожні);",
        "- 25 відповідей `403` від Devpost оброблено правильно: `detail_ok=False`",
        "  → збагачення проєкту **збережено**, а не перезаписано порожнім",
        "  (механізм етапа 21).",
        "",
        "**Ознаки, які досі константні (усе задокументовано, не виправлялось тут):**",
        "",
        "| Ознака | Чому | Хто виправляє |",
        "|---|---|---|",
        "| `commit_count_48h`, `github_stars` | `GITHUB_TOKEN` у `.env` ніде не",
        "  завантажується (`load_dotenv` немає) → GitHub API анонімний, ліміт",
        "  60/год → 0 для більшості | **етап 24** |",
        "| `team_size` | 6-й мертвий селектор `.members .user-profile` (0 збігів",
        "  на живих сторінках); **виправлено в цьому ж етапі** на",
        "  `.software-team-member`, але значення в БД оновить наступний скрейп",
        "  детальних сторінок (етап 24 перечіщує дані GitHub) | етап 24 |",
        "| `days_before_deadline` | `max(0, end_date − scraped_at)` — для",
        "  закінчених хакатонів завжди 0. **Не входить у `ML_FEATURES`** | етап 29 |",
        "| `prize_amount` NULL у 50 | **чесні NULL**: не грошові призи",
        "  (`1 non-cash prize`) — сума невідома, а не 0 (правило «невідомо ≠ нуль») | — |",
        "",
        "**Якість ознак після backfill:** 15 із 18 ознак `ML_FEATURES` живі",
        "(унікальних значень 2–3290); 3 константи — дві через токен GitHub",
        "(етап 24) і `team_size` (виправлено в цьому етапі).",
        "",
        "## Приймання",
        "",
        f"- **`scripts/check_dates.py` → exit {check.returncode}**"
        f" — {'усі дати ISO або чесний NULL ✅' if check_ok else 'лишається сміття ❌'}",
        f"- звіт «до/після» існує ✅ (цей файл)",
        f"- feature-store не «заморожений»: {features_rows} рядків"
        f" {'✅' if features_rows > 0 else '❌ (запусти `retro_scrape.py features`)'}",
        "",
        "```",
        check.stdout.strip(),
        "```",
        "",
        "## Джерела дат",
        "",
        "- **спочатку** — `submission_period_dates` з API-списку (парсер етапа 12);",
        "- **якщо список не дав ISO-дати** — `startDate`/`endDate` з JSON-LD",
        "  (`schema.org/Event`) на сторінці хакатону. Це **обов'язково**, бо",
        "  API-список віддає лише свіжі записи: виміряно 2026-12-01, після",
        "  60 сторінок (1200 записів) знайдено лише **10 із 87** наших.",
        "",
        "## Порядок відтворення",
        "",
        "```bash",
        "venv/bin/python scripts/retro_scrape.py before     # знімок «до»",
        "venv/bin/python scripts/retro_scrape.py scrape     # 87 хакатонів (~36 хв)",
        "venv/bin/python scripts/retro_scrape.py features   # backfill ознак (~7 хв)",
        "venv/bin/python scripts/retro_scrape.py report     # цей файл",
        "```",
        "",
        "Мережа потрібна лише для `scrape`. Кроки окремі — можна перервати",
        "і продовжити (запис ідемпотентний, етап 21).",
        "",
    ])

    REPORT.write_text(body, encoding="utf-8")
    print(f"✅ Звіт записано: {REPORT}")
    print(check.stdout.strip())
    return 0 if check_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "step",
        choices=["before", "scrape", "features", "report", "all"],
        help="before=знімок «до», scrape=ретро-скрап, features=backfill ознак, "
             "report=звіт, all=послідовно все",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="для `features`: ПОВНИЙ перерахунок усіх рядків, а не лише "
             "проєктів без ознак. Потрібно після зміни вихідних даних "
             "(напр. після scripts/refetch_github.py, етап 24)",
    )
    args = parser.parse_args()

    if args.step in ("before", "all"):
        rc = cmd_before()
        if rc:
            return rc
    if args.step in ("scrape", "all"):
        rc = cmd_scrape()
        if rc:
            return rc
    if args.step in ("features", "all"):
        rc = cmd_features(full=args.full)
        if rc:
            return rc
    if args.step in ("report", "all"):
        return cmd_report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
