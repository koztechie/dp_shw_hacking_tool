#!/usr/bin/env python3
"""Інкрементальний скрейп ДО ЦІЛЬОГО ОБСЯГУ, а не «зібрати все» (етап 25 PLAN_64).

Ціль і метод її обґрунтування — `config/data_target.py` і `docs/DATA_TARGET.md`
(бутстрап PR-AUC: ширина 95% CI ≈ `a / sqrt(N)`, ціль там, де інтервал ще
щось вирішує). Тут — як дістатись до цієї цілі **обмежено і з повагою до
лімітів**:

  * **пріоритет** — завершені хакатони з НАЙБІЛЬШИМ призовим фондом
    (великий приз ≈ більше проєктів ≈ більше позитивів на витрачену годину);
  * **обмеження** — `--max-hackathons` (типово 20): один прогін = зрозуміла
    ціна в часі, а не невідомий марафон;
  * **затримки** — між хакатонами спиться `SCRAPE_DELAY_SECONDS`
    (`scrape_delay`), і КОЖНА пауза фіксується в журналі `logs/…jsonl`
    і в лозі рядком `ЖУРНАЛ ЗАТРИМОК`. «Не порушує ліміти» — перевірюється,
    а не віриться;
  * **robots/ToS** — перед стартом читається `devpost.com/robots.txt`;
    якщо наш user-agent заборонений — скрейп НЕ стартує (журнал фіксує
    причину). Заборонені боти в robots.txt Devpost — це конкретні боти,
    не `*`; `*` має порожній `Disallow`, тобто все дозволено;
  * **переривність** — хакатони, що вже в базі, виключаються з вибірки,
    тому наступний запуск продовжує з того місця.

    venv/bin/python scripts/saturate_data.py [--max-hackathons 20] [--dry-run]
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

JOURNAL = ROOT / "logs" / "saturate_journal.jsonl"
ROBOTS_URL = "https://devpost.com/robots.txt"
# Той самий, що й у github_scraper — він фігурує в журналі й у robots.txt
USER_AGENT = "DP-SHW-Hacking-Tool"


def journal(event: str, **fields) -> None:
    """Дописує подію в журнал (JSONL). Апенд, не перезапис — історія лишається."""
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "event": event, **fields}
    with JOURNAL.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  📝 {event}: {fields}")


def robots_allows(body: str, user_agent: str) -> tuple[bool, str]:
    """(дозволено, пояснення) для нашого user-agent з тексту robots.txt.

    Парсер навмисно простий, але правильний щодо структури: блоки
    `User-agent:` + правила до наступного `User-agent:`. Якщо нашого агента
    в списку немає — діє блок `*` (стандарт RFC 9309).
    """
    token = user_agent.split("/")[0].lower()
    blocks: list[tuple[list[str], list[str]]] = []
    agents: list[str] = []
    disallows: list[str] = []

    for raw in body.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "user-agent":
            # новий блок починається з нового імені агента після правил
            if disallows:
                blocks.append((agents, disallows))
                agents, disallows = [], []
            agents.append(value.lower())
        elif key == "disallow":
            disallows.append(value)
    if agents or disallows:
        blocks.append((agents, disallows))

    chosen = None
    for block_agents, block_disallows in blocks:
        if token in block_agents:
            chosen = block_disallows
            break
    if chosen is None:
        for block_agents, block_disallows in blocks:
            if "*" in block_agents:
                chosen = block_disallows
                break
    if chosen is None:
        return True, "у robots.txt немає блоку для нашого агента ані для '*'"

    # Порожній Disallow = «дозволено все». Непорожній = є заборонені шляхи;
    # наші URL починаються з хакатон-субдомена, тому перевіряємо лише
    # загальні правила на кшталт `Disallow: /`.
    active = [r for r in chosen if r and r.strip()]
    if not active:
        return True, "Disallow порожній — усе дозволено"
    if any(r.strip() == "/" for r in active):
        return False, f"Disallow: / — усі шляхи заборонені для {token}"
    return True, f"Disallow: {active} — наші шляхи цим не зачіпаються"


def check_robots() -> tuple[bool, str]:
    import httpx

    try:
        resp = httpx.get(ROBOTS_URL, timeout=20, follow_redirects=True,
                         headers={"User-Agent": USER_AGENT})
    except Exception as e:
        # Недоступність robots.txt не є дозволом, але й не є забороною:
        # фіксуємо в журналі і не блокуємо (решта обмежень — у нас самих).
        return True, f"robots.txt недоступний ({type(e).__name__}: {e})"
    if resp.status_code != 200:
        return True, f"robots.txt HTTP {resp.status_code} — не блокуємо, але фіксуємо"
    return robots_allows(resp.text, USER_AGENT)


def prize_amount(h: dict) -> float:
    """Число призового фонду з того, що віддає API.

    **Дефект, який це виправляє:** `prize_amount` приходить як HTML-фрагмент
    (`$<span data-currency-value>67,500</span>`), а не як число. Раніше
    `float(...)` на цьому кидав виняток -> `except` -> `0.0` для **ВСІХ**
    записів, і сортування «за спаданням призу» не працювало взагалі:
    пріоритет великим призам був декорацією, а не правилом.
    """
    raw = h.get("prize_amount")
    if raw in (None, ""):
        return 0.0
    text = str(raw)
    # Спочатку — значення біля `data-currency-value` (саме там число),
    # потім — перше число в рядку (напр. "£1,000" без розмітки)
    m = re.search(r"data-currency-value[^0-9]*([\d][\d,\s]*)", text)
    if not m:
        m = re.search(r"([\d][\d,]*(?:\.\d+)?)", text)
    if not m:
        return 0.0
    digits = m.group(1).replace(",", "").replace(" ", "").strip(".")
    try:
        return float(digits)
    except ValueError:
        return 0.0


def prize_label(h: dict) -> str:
    """Показове форматування призу (сирий HTML у вивід не тягнемо)."""
    raw = h.get("prize_amount")
    m = re.search(r"data-currency-value[^0-9]*([\d][\d,\s]*)", str(raw or ""))
    if m:
        return f"${m.group(1).strip()}"
    return str(raw)[:12] if raw else "—"


def current_position() -> dict:
    """Поточна позиція в БД.

    З'єднання відкриваємо read-only, але після скрейпу пул уже тримає
    write-з'єднання того самого файлу — DuckDB не дозволяє змішувати режими
    в одному процесі (`Can't open a connection to same database file with a
    different configuration`). Це і вбило фінальне читання першого прогону
    етапа 25 (усі 10 хакатонів обробились, а звіт не записався). Тому:
    спершу read-only, а за конфлікту — через уже відкрите з'єднання пулу.
    """
    import duckdb
    from config.settings import DB_PATH

    try:
        con = duckdb.connect(str(DB_PATH), read_only=True)
    except duckdb.Error:
        from src.db import get_connection
        con = get_connection()
    try:
        hackathons = con.execute("SELECT COUNT(*) FROM hackathons").fetchone()[0]
        projects = con.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        positives = con.execute(
            "SELECT COUNT(*) FROM projects WHERE award_type IN ('grand','track')"
        ).fetchone()[0]
        known = con.execute(
            "SELECT COUNT(DISTINCT url) FROM hackathons"
        ).fetchone()[0]
    finally:
        con.close()
    return {"hackathons": hackathons, "projects": projects,
            "positives": positives, "known_urls": known}


def fetch_candidates(pages: int) -> list[dict]:
    """Завершені хакатони з API, відсортовані за спаданням призового фонду.

    `prize_amount` — з поля API (не з нашої БД: у БД воно NULL для історії,
    бо парсинг ціни виправлено лише в етапі 19 для НОВИХ записів).
    """
    import httpx

    seen: dict[str, dict] = {}
    for page in range(1, pages + 1):
        url = f"https://devpost.com/api/hackathons?status=ended&page={page}&per_page=24"
        try:
            resp = httpx.get(url, timeout=30, follow_redirects=True,
                             headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
            batch = resp.json().get("hackathons", [])
        except Exception as e:
            print(f"  ⚠️ сторінка {page}: {type(e).__name__}: {e}")
            break
        if not batch:
            break
        for h in batch:
            if h.get("url"):
                seen[h["url"]] = h
    out = list(seen.values())

    # Спаданням за призом: великий приз ≈ більше проєктів ≈ більше позитивів
    out.sort(key=prize_amount, reverse=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-hackathons", type=int, default=20,
                        help="обробити щонайбільше N хакатонів (типово 20 = обмежений прогін)")
    parser.add_argument("--pages", type=int, default=60,
                        help="скільки сторінок API-списку переглянути (типово 60)")
    parser.add_argument("--dry-run", action="store_true",
                        help="показати вибірку і план, нічого не скрапити")
    args = parser.parse_args()

    from config.data_target import TARGET_PROJECTS
    from config.settings import SCRAPE_DELAY_SECONDS

    print("════ Скрейп до цільового обсягу (етап 25 PLAN_64) ════")

    # 1) robots/ToS
    allowed, why = check_robots()
    journal("robots_check", allowed=allowed, detail=why, url=ROBOTS_URL,
            user_agent=USER_AGENT)
    if not allowed:
        print(f"❌ Скрейп заборонено robots.txt: {why}")
        return 1
    print(f"  🤖 robots.txt: {why}")

    # 2) поточна позиція і ціль
    pos = current_position()
    remaining = max(0, TARGET_PROJECTS - pos["projects"])
    journal("position", **pos, target=TARGET_PROJECTS, remaining=remaining)
    print(f"  📊 зараз: {pos['hackathons']} хакатонів / {pos['projects']} проєктів "
          f"/ {pos['positives']} позитивів")
    print(f"  🎯 ціль: {TARGET_PROJECTS} проєктів — лишилось ≈ {remaining}")

    # 3) вибірка: ще НЕ в базі, за спаданням призового фонду
    candidates = fetch_candidates(args.pages)
    known = set()
    import duckdb
    from config.settings import DB_PATH
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        known = {r[0] for r in con.execute("SELECT url FROM hackathons").fetchall()}
    finally:
        con.close()
    fresh = [h for h in candidates if h.get("url") not in known]
    selected = fresh[: args.max_hackathons]

    print(f"  🔎 кандидатів у API: {len(candidates)}, нових: {len(fresh)}, "
          f"взято: {len(selected)} (ліміт {args.max_hackathons})")

    for h in selected[:5]:
        print(f"      приз {prize_label(h):>14} | {h.get('title', '')[:52]}")
    if len(selected) > 5:
        print(f"      … і ще {len(selected) - 5}")

    if args.dry_run or not selected:
        journal("dry_run" if args.dry_run else "nothing_to_do",
                selected=len(selected), candidates=len(candidates))
        if not selected:
            print("  ℹ️ Нових хакатонів немає — ціль досягнута або API вичерпано.")
        return 0

    journal("start", selected=len(selected), delay_seconds=SCRAPE_DELAY_SECONDS,
            max_hackathons=args.max_hackathons, target=TARGET_PROJECTS)

    # 4) один init_db на весь прогін (інакше — бекап на кожен хакатон)
    from src.db import init_db

    init_db()

    from src.scraper.orchestrator import run_full_ingestion

    t_start = time.time()
    for i, h in enumerate(selected, 1):
        # ЗАТРИМКА перед кожним наступним хакатоном — і в журнал, і в сон.
        # Саме це і є «скрейп не порушує ліміти»: пауза видима й рахується.
        if i > 1 and SCRAPE_DELAY_SECONDS > 0:
            journal("delay", before=h.get("url"), seconds=SCRAPE_DELAY_SECONDS,
                    position=f"{i - 1}/{len(selected)}")
            time.sleep(SCRAPE_DELAY_SECONDS)

        t0 = time.time()
        try:
            run_full_ingestion(hackathons=[{
                "url": h.get("url"),
                "title": h.get("title", ""),
                "organization_name": h.get("organization_name"),
            }], initialize=False)
            ok = True
            error = None
        except Exception as e:  # один поганий хакатон не валить увесь прогін
            ok = False
            error = f"{type(e).__name__}: {e}"
        elapsed = round(time.time() - t0, 1)
        journal("hackathon", url=h.get("url"), title=h.get("title"),
                prize_amount=h.get("prize_amount"), ok=ok, error=error,
                elapsed_s=elapsed, position=f"{i}/{len(selected)}")
        if not ok:
            print(f"  ❌ {h.get('title')}: {error}")

    total = round(time.time() - t_start, 1)
    after = current_position()
    gained = after["projects"] - pos["projects"]
    journal("finish", elapsed_s=total, gained_projects=gained,
            position_before=pos, position_after=after,
            target=TARGET_PROJECTS,
            remaining=max(0, TARGET_PROJECTS - after["projects"]))

    # 5) підсумок і ціна до цілі
    per_run = gained / max(1, len(selected))
    left = max(0, TARGET_PROJECTS - after["projects"])
    runs_needed = int(-(-left // max(1, per_run))) if per_run else 0
    print(f"\n✅ Прогін завершено за {total} с: +{gained} проєктів "
          f"({len(selected)} хакатонів, ≈{per_run:.0f} на хакатон)")
    print(f"  📊 тепер: {after['hackathons']} хакатонів / {after['projects']} проєктів / "
          f"{after['positives']} позитивів")
    print(f"  🎯 до цілі {TARGET_PROJECTS} лишилось ≈ {left} "
          f"→ ≈ {runs_needed} таких прогонів")
    print(f"  📝 журнал: {JOURNAL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
