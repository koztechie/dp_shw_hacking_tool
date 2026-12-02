"""Контракт даних синхронізований з DDL (етап 17 PLAN_64).

Правило антикрихкості: без контракту кожен модуль вигадує власну семантику
(подвійна правда). Цей тест робить `docs/DATA_CONTRACT.md` обов'язковим:
нова колонка в `MIGRATIONS` без опису в контракті — червоний прогін.
"""
import re
from pathlib import Path

from src.db import MIGRATIONS

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "docs" / "DATA_CONTRACT.md"
DB_PY = ROOT / "src" / "db.py"
TABLES = ("hackathons", "projects", "features")

# Токени в контракті, які НЕ є колонками цієї таблиці:
#  - назви таблиць/модулів;
#  - `award_type` — майбутня колонка етапу 20 (тут описана, щоб не загубити);
#  - `feature_store` — модуль;
#  - `end_date` — крос-посилання на колонку ІНШОЇ таблиці (features залежить
#    від неї через days_before_deadline);
#  - `v1`/`v3`/`v4`/`v5` — назви міграцій, а не колонки.
#  - `grand`/`track`/`participation`/`none` — значення переліку
#    `projects.award_type` (етап 20), а не колонки.
#  - `no_url`/`not_found`/`invalid_url`/`rate_limited`/`forbidden`/
#    `fetch_error`/`detail_unavailable`/`not_fetched` — значення
#    `projects.github_null_reason` (етап 24), а не колонки.
ALLOWED_NON_COLUMNS = {
    "hackathons", "projects", "features", "predictions", "feedback",
    "experiments", "ai_calls", "audit_log", "prompts", "schema_version",
    "ml_features", "feature_store", "award_type", "end_date",
    "v1", "v3", "v4", "v5",
    "grand", "track", "participation", "none",
    "no_url", "not_found", "invalid_url", "rate_limited", "forbidden",
    "fetch_error", "detail_unavailable", "not_fetched",
}


def _ddl_columns(table: str) -> set:
    """Колонки таблиці з MIGRATIONS (CREATE + пізніші ALTER ... ADD COLUMN)."""
    ddl = "\n".join(MIGRATIONS)
    columns = set()
    for raw in ddl.split(";"):
        # Прибираємо SQL-коментарі (-- ...): вони містять слова з комами
        stmt = re.sub(r"--[^\n]*", "", raw).strip()
        if stmt.startswith(f"CREATE TABLE IF NOT EXISTS {table} "):
            body = stmt[stmt.index("(") + 1: stmt.rindex(")")]
            for line in body.split(","):
                tokens = line.strip().split()
                if not tokens:
                    continue
                name = tokens[0]
                if name.upper() in {"PRIMARY", "FOREIGN", "CONSTRAINT", "UNIQUE", "CHECK"}:
                    continue
                columns.add(name)
        match = re.match(rf"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS (\w+)", stmt)
        if match:
            columns.add(match.group(1))
    return columns


def _contract_section(table: str) -> str:
    """Розділ документа '## N. Таблиця `X`' (до наступного '## ')."""
    text = CONTRACT.read_text(encoding="utf-8")
    for part in re.split(r"^## ", text, flags=re.M):
        first_line = part.split("\n", 1)[0]
        if f"Таблиця `{table}`" in first_line:
            return part
    return ""


def test_contract_file_exists():
    assert CONTRACT.exists(), "docs/DATA_CONTRACT.md відсутній — контракт обов'язковий"


def test_db_py_references_contract():
    """Посилання на контракт є в коді (docstring/коментар біля MIGRATIONS)."""
    source = DB_PY.read_text(encoding="utf-8")
    assert "docs/DATA_CONTRACT.md" in source, (
        "src/db.py має посилатись на docs/DATA_CONTRACT.md (етап 17 PLAN_64)"
    )


def test_every_ddl_column_is_documented():
    """Кожна колонка DDL описана в контракті (прямий напрямок)."""
    text = CONTRACT.read_text(encoding="utf-8")
    for table in TABLES:
        columns = _ddl_columns(table)
        assert columns, f"не вдалося розібрати DDL таблиці {table}"
        missing = sorted(c for c in columns if f"`{c}`" not in text)
        assert not missing, (
            f"У docs/DATA_CONTRACT.md не описано колонки {table}: {missing}"
        )


def test_contract_has_no_unsupported_columns():
    """Зворотній напрямок: колонки в контракті існують у DDL (або дозволені)."""
    for table in TABLES:
        section = _contract_section(table)
        assert section, f"немає розділу 'Таблиця `{table}`' у контракті"
        ddl_columns = _ddl_columns(table)
        tokens = re.findall(r"`([a-z_][a-z0-9_]*)`", section)
        unknown = sorted(
            t for t in set(tokens)
            if t not in ddl_columns and t not in ALLOWED_NON_COLUMNS
        )
        assert not unknown, (
            f"Розділ `{table}` описує колонки, яких немає в DDL: {unknown}"
        )


def test_contract_answers_f6_f9():
    """Контракт відповідає на питання фактів F6–F9 (приймання етапу)."""
    text = CONTRACT.read_text(encoding="utf-8")
    # F6: зламані дати і посилання на етап виправлення
    assert "F6" in text and "start_date" in text and "period_parser" in text
    # F7: prize_total / participant_count як відомі дефекти
    assert "F7" in text and "Unknown" in text and "participant_count" in text
    # F8: шум у мітках через Participation
    assert "F8" in text and "Participation" in text and "participation" in text
    # F9: відсутність GitHub і нулі-заглушки
    assert "F9" in text and "github_url" in text and "невідомо" in text


def test_winner_definition_present():
    """Робоча дефініція «переможець» зафіксована буквально."""
    text = CONTRACT.read_text(encoding="utf-8")
    assert "is_winner = (prize_track IS NOT NULL)" in text
    assert "award" in text and "NULL" in text
