"""Інтеграційні тести резервного копіювання (етап 11 PLAN_64).

Відмінність від `tests/unit/test_backup_restore.py`: там — моки `shutil`,
тут — **справжній** бекап справжньої тестової БД і справжня перевірка
відновлення (розпакування gzip → відкриття DuckDB → звірка лічильників).

Головне правило: жодного запису у виробничий `data/` — усі шляхи
ведуть у тестову директорію.
"""
import gzip
import shutil
from pathlib import Path
from unittest.mock import patch

import duckdb
import pytest

from src.db_backup import backup_database

PRODUCTION_DATA = Path(__file__).resolve().parents[2] / "data"


@pytest.fixture
def backups_dir(test_db):
    """Каталог бекапів поруч із тестовою БД (правило: поруч із БД)."""
    return Path(test_db).parent / "backups"


def _run_backup(db_path, backups_dir):
    """Робить один бекап і повертає файли, створені під час цього виклику.

    Порівнюємо за mtime, а не за іменем: імені мають гранулярність 1 с, тож
    два бекапи в межах секунди отримали б однакове ім'я і «новий» виглядав
    би як відсутній (саме так і впав перший варіант тесту).
    """
    import time

    started = time.time() - 0.001
    with patch("src.db_backup.DB_PATH", Path(db_path)):
        backup_database()
    if not backups_dir.exists():
        return []
    return sorted(
        p for p in backups_dir.glob("dp_shw_*.duckdb.gz") if p.stat().st_mtime >= started
    )


def test_backup_creates_gzip_next_to_db(test_db, backups_dir):
    """Бекап створюється поруч із БД, стиснутий і непорожній."""
    created = _run_backup(test_db, backups_dir)

    assert len(created) == 1, f"очікувався рівно один новий бекап, отримано: {created}"
    backup = backups_dir / created[0]

    assert backup.stat().st_size > 0
    with open(backup, "rb") as f:
        assert f.read(2) == b"\x1f\x8b", "файл не є gzip"
    # Каталог бекапів має бути В тестовій директорії, а не у виробничому data/
    assert PRODUCTION_DATA not in backup.parents, f"бекап потрапив у виробничі дані: {backup}"


def test_backup_roundtrip_preserves_row_counts(test_db, backups_dir, tmp_path):
    """Відновлення: розпакований бекап відкривається і має ті самі лічильники."""
    created = _run_backup(test_db, backups_dir)
    assert created, "бекап не створено"
    backup = backups_dir / created[0]

    restored = tmp_path / "restored.duckdb"
    with gzip.open(backup, "rb") as f_in, open(restored, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)

    src = duckdb.connect(str(test_db), read_only=True)
    dst = duckdb.connect(str(restored), read_only=True)
    try:
        for table in ("hackathons", "projects", "features", "predictions", "audit_log"):
            expected = src.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            actual = dst.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            assert actual == expected, f"{table}: у бекапі {actual}, у джерелі {expected}"
    finally:
        src.close()
        dst.close()


def test_backup_rotation_keeps_at_most_seven(test_db, backups_dir):
    """Антикрихкість: старі бекапи не накопичуються безмежно (ліміт 7)."""
    backups_dir.mkdir(parents=True, exist_ok=True)
    for i in range(10):
        (backups_dir / f"dp_shw_2020010{i}_000000.duckdb.gz").write_bytes(b"old")

    _run_backup(test_db, backups_dir)

    remaining = list(backups_dir.glob("dp_shw_*.duckdb.gz"))
    assert len(remaining) == 7, f"має лишитись 7 копій, знайдено {len(remaining)}"


def test_missing_database_produces_no_backup(tmp_path, backups_dir):
    """Якщо БД немає — бекап не створюється (і не падає)."""
    created = _run_backup(tmp_path / "no_such_db.duckdb", backups_dir)
    assert created == [], f"бекап створено для неіснуючої БД: {created}"
