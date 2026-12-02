#!/usr/bin/env python3
"""Перерахунок метрик GitHub для проєктів, де їх ще немає (етап 24 PLAN_64, крок ③).

ЧОМУ окремо від скрапера: міграція v7 свідомо зробила наявні `0` → `NULL`
(бо `0` не відрізняв «README порожній» від «не знято через ліміт»), тож після
неї дані треба ОТРИМАТИ ЗАНОВО — вже з увімкненим `GITHUB_TOKEN`
(5000 запитів/год замість 60 анонімних).

Кого чіпає: лише рядки `github_url <> ''` **і** `github_null_reason IS NOT NULL`.
Тобто `no_url` (репозиторію немає) і вже отримані значення (`reason IS NULL`)
не витрачають квоту. Після успіху причина стає NULL — отже наступний запуск
скрипта їх пропустить: **запуск переривний і повторюваний**.

Ліміт: при `rate_limited`/`forbidden` скрипт ЗУПИНЯЄТЬСЯ (далі кожен запит
просто спалює квоту). Запусти знову, коли ліміт відновиться.

    venv/bin/python scripts/refetch_github.py [--limit N] [--dry-run]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Затримка між репозиторіями. Виміряно 2026-12-02: при ~93 запитах/хв
# (0.35 с паузи) спрацював ВТОРИННИЙ (абуз) ліміт GitHub після 248 репо,
# хоча первинний ліміт ще мав 4185 із 5000. Тому ціль — ~65 запитів/хв:
# 3 запити на репо + пауза ≈ 2.75 с -> ~65/хв.
DELAY_SECONDS = 1.1


def _rows_needing_fetch(con) -> list[tuple[str, str]]:
    """Рядки, у яких метрики ще не отримані.

    Умова — **за самою метрикою** (`github_stars IS NULL`), а не за причиною.
    Причина: після міграції `v7` лишились успадковані рядки з
    `readme_length` наявним, а `github_stars` NULL (колонки раніше не було) —
    у них `github_null_reason IS NULL`, тобто за причиною скрипт їх ніколи
    б не помітив. Ставши за наявністю метрики, ми накриваємо й їх.

    `github_url = ''` не потрапляє (репозиторію немає — квота була б
    викинута в порожнє), а вже отримані значення теж не потрапляють.
    """
    return con.execute(
        """SELECT id, github_url FROM projects
           WHERE github_url IS NOT NULL AND github_url <> ''
             AND github_stars IS NULL
           ORDER BY id"""
    ).fetchall()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=0,
                        help="обробити щонайбільше N репозиторіїв (0 = усі)")
    parser.add_argument("--dry-run", action="store_true",
                        help="лише показати, кого торкнувся б запуск")
    args = parser.parse_args()

    from config.settings import DB_PATH
    from src.scraper.github_scraper import (
        GITHUB_TOKEN, REASON_RATE_LIMITED, get_github_metrics,
    )
    import duckdb

    if not GITHUB_TOKEN:
        print("❌ GITHUB_TOKEN не завантажено — анонімний ліміт 60/год не дасть"
              " нічого корисного. Перевір .env і config/settings.py.")
        return 1

    con = duckdb.connect(str(DB_PATH))
    try:
        pending = _rows_needing_fetch(con)
    finally:
        con.close()

    if args.limit:
        pending = pending[: args.limit]

    print(f"🔑 токен: встановлено (ліміт ~5000 запитів/год)")
    print(f"📊 до перерахунку: {len(pending)} репозиторіїв "
          f"(3 запити кожен ≈ {len(pending) * 3} викликів API)")
    if args.dry_run:
        for pid, url in pending[:10]:
            print(f"   {pid[:8]} {url}")
        print(f"   ... і ще {max(0, len(pending) - 10)}")
        return 0

    from src.scraper.github_scraper import REASON_NOT_FOUND

    con = duckdb.connect(str(DB_PATH))
    done = updated = skipped = 0
    consecutive_errors = 0
    stopped_reason = None
    try:
        for pid, url in pending:
            m = get_github_metrics(url)
            reason = m.get("null_reason")

            # Ліміт вичерпано: далі кожен запит — викинута квота.
            # ЗУПИНЯЄМОСЬ ЛИШЕ на ліміті: `forbidden` — це властивість саме
            # цього репозиторію, і одна відмова не має зупиняти цілий прогін.
            if reason == REASON_RATE_LIMITED:
                stopped_reason = reason
                print(f"\n⏸ Ліміт GitHub API ({reason}) після {done} репозиторіїв — "
                      f"зупиняюсь. Запусти скрипт знову пізніше: він продовжить "
                      f"з того місця (переривний).", flush=True)
                break

            # Збій мережі: зупиняємось ЛИШЕ після послідовних помилок.
            # Один випадковий збій одного репозиторію не має зупиняти цілий
            # прогін (так і сталося з 301 на перейменованому репозиторії,
            # див. `_get` у github_scraper). Записувати `fetch_error` не
            # шкідливо: причини лишається непорожньою, отже рядок знову
            # потрапить у наступний запуск.
            if reason == "fetch_error":
                consecutive_errors += 1
                if consecutive_errors >= 15:
                    stopped_reason = reason
                    print(f"\n⏸ {consecutive_errors} послідовних помилок мережі — "
                          f"схоже, недоступна мережа/API. Зупиняюсь.")
                    break
            else:
                consecutive_errors = 0

            # Відсутність репозиторію (404) — відповідь, а не збій: пишемо
            # чесні NULL і продовжуємо
            if reason == REASON_NOT_FOUND:
                skipped += 1

            con.execute(
                """UPDATE projects SET
                       readme_length = ?, commit_count_48h = ?,
                       github_stars = ?, repo_size = ?, repo_issues = ?,
                       github_null_reason = ?
                   WHERE id = ?""",
                [m["readme_length"], m["commit_count_48h"], m["github_stars"],
                 m["repo_size"], m["repo_issues"], reason, pid],
            )
            updated += 1
            done += 1

            if done % 100 == 0:
                con.commit()
                print(f"   … {done}/{len(pending)} (з них 404: {skipped})", flush=True)
                time.sleep(DELAY_SECONDS)
            else:
                time.sleep(DELAY_SECONDS)

        con.commit()
    finally:
        con.close()

    # Підсумок
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        stats = con.execute(
            """SELECT github_null_reason, COUNT(*) FROM projects
               WHERE github_url <> '' GROUP BY 1 ORDER BY 2 DESC"""
        ).fetchall()
        ok = con.execute(
            """SELECT COUNT(*) FROM projects
               WHERE github_url <> '' AND github_null_reason IS NULL"""
        ).fetchone()[0]
        violation = con.execute(
            """SELECT COUNT(*) FROM projects
               WHERE (github_url IS NULL OR github_url = '') AND readme_length > 0"""
        ).fetchone()[0]
    finally:
        con.close()

    print(f"\n✅ Оброблено {done}/{len(pending)}, оновлено {updated}, 404: {skipped}")
    if stopped_reason:
        print(f"   причина зупинки: {stopped_reason}")
    print(f"   метрики отримано: {ok}")
    print(f"   розподіл причин серед рядків З github_url: {stats}")
    print(f"   ПОРУШЕННЯ приймання (github_url NULL але readme>0): {violation}")
    return 0 if violation == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
