#!/usr/bin/env python3
"""Перевірка якості дат у `hackathons` (етап 18 PLAN_64).

Приймання етапа 23 (ретро-скрапинг): exit 0 — усі дати ISO або NULL.
ДО ретро-скрапингу очікувано exit 1 із боргом у 87 рядків — це НЕ збій
системи, а виміряний борг даних (факт F6), який закриє етап 23.

Виклик:  venv/bin/python scripts/check_dates.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import duckdb  # noqa: E402

from config.settings import DB_PATH  # noqa: E402

ISO_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


def main() -> int:
    if not Path(DB_PATH).exists():
        print(f"БД не знайдено: {DB_PATH}")
        return 1

    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        total, iso_ok, nulls = con.execute(
            f"""
            SELECT COUNT(*),
                   COUNT(*) FILTER (
                       WHERE start_date IS NOT NULL
                         AND regexp_matches(start_date, '{ISO_PATTERN}')
                   ),
                   COUNT(*) FILTER (WHERE start_date IS NULL)
            FROM hackathons
            """
        ).fetchone()
        junk = total - iso_ok - nulls

        # Прапорець якості є лише після міграції v3
        has_flag = con.execute(
            "SELECT COUNT(*) FROM information_schema.columns "
            "WHERE table_name = 'hackathons' AND column_name = 'date_parse_ok'"
        ).fetchone()[0] > 0
        flag_stats = None
        if has_flag:
            flag_stats = con.execute(
                "SELECT COUNT(*) FILTER (WHERE date_parse_ok IS TRUE), "
                "       COUNT(*) FILTER (WHERE date_parse_ok IS FALSE), "
                "       COUNT(*) FILTER (WHERE date_parse_ok IS NULL) "
                "FROM hackathons"
            ).fetchone()

        # Так само: кінець періоду
        end_bad = con.execute(
            f"""
            SELECT COUNT(*) FROM hackathons
            WHERE end_date IS NOT NULL AND NOT regexp_matches(end_date, '{ISO_PATTERN}')
            """
        ).fetchone()[0]
    finally:
        con.close()

    print("════ Якість дат у hackathons ════")
    print(f"  хакатонів:                     {total}")
    print(f"  start_date ISO:                {iso_ok}")
    print(f"  start_date NULL (чесний):      {nulls}")
    print(f"  start_date СМІТТЯ (не-ISO):    {junk}   <-- факт F6")
    print(f"  end_date СМІТТЯ (не-ISO):      {end_bad}")
    if flag_stats:
        print(f"  date_parse_ok TRUE/FALSE/NULL: {flag_stats[0]}/{flag_stats[1]}/{flag_stats[2]}")
    else:
        print("  date_parse_ok: колонки немає (міграція v3 не застосована — запусти застосунок)")

    if junk == 0 and end_bad == 0:
        print("✅ ПРИЙМАННЯ: всі дати ISO або NULL")
        return 0

    print(f"❌ БОРГ ДАНИХ: {junk + end_bad} не-ISO рядків.")
    print("   Це очікувано ДО етапу 23 (ретро-скрапинг 87 хакатонів).")
    print("   Після етапу 23 скрипт має повертати exit 0.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
