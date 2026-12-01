"""Спостережуваність ШІ: запис викликів каскаду і агрегація для /metrics.

Етап 15 PLAN_64. Джерело правди — таблиця `ai_calls` (міграція v2 у
`src/db.py`). Без цих вимірювань неможливо сказати, чи «максимально точно»:
зміна промпту/моделі порівнюється саме тут (latency, % валідності JSON,
частка першого проходу, використання рівнів каскаду).

Правило аніткрихкості: запис метрик НІКОЛИ не валить основний виклик —
усі функції нижче — best-effort (try/except + лог), бо додавання вимірювань
не має створювати нових способів зламатись.
"""
from src.db import get_connection
from src.logger import logger
from src.utils.metrics import (
    AI_CALLS_BY_LEVEL,
    AI_FIRST_PASS_PCT,
    AI_LATENCY_AVG_MS,
    AI_LATENCY_P95_MS,
    AI_SCHEMA_VALID_PCT,
)

MAX_ERROR_LEN = 500


def _as_int(value):
    """Метрика має бути цілим числом або None (провайдер може віддати щось дивне)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def record_ai_call(
    *,
    task: str,
    provider: str,
    model: str,
    status: str,
    latency_ms: int,
    tokens_in: int = None,
    tokens_out: int = None,
    schema_ok: bool = None,
    first_pass: bool = None,
    error: str = None,
) -> None:
    """Пише один рядок про виклик каскаду. Не кидає винятків."""
    try:
        con = get_connection()
        try:
            con.execute(
                """
                INSERT INTO ai_calls
                    (task, provider, model, status, latency_ms,
                     tokens_in, tokens_out, schema_ok, first_pass, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (task or "unknown")[:100],
                    (provider or "unknown")[:50],
                    (model or "")[:100],
                    (status or "unknown")[:50],
                    _as_int(latency_ms) or 0,
                    _as_int(tokens_in),
                    _as_int(tokens_out),
                    schema_ok if isinstance(schema_ok, bool) else None,
                    first_pass if isinstance(first_pass, bool) else None,
                    (error or "")[:MAX_ERROR_LEN] or None,
                ],
            )
            con.commit()
        finally:
            con.close()
    except Exception as e:  # метрики не мають валити основний виклик
        logger.warning(f"ai_calls: не вдалося записати метрику ШІ ({e})")


def collect_ai_metrics() -> dict:
    """Агрегує `ai_calls` для /metrics. Повертає порожній dict, якщо БД недоступна."""
    out = {"levels": [], "schema_valid_pct": None, "first_pass_pct": None,
           "p95_ms": None, "avg_ms": None, "total": 0}
    try:
        con = get_connection(read_only=True)
        try:
            out["levels"] = [
                {"provider": p, "status": s, "count": c}
                for p, s, c in con.execute(
                    "SELECT provider, status, COUNT(*) FROM ai_calls GROUP BY 1, 2 ORDER BY 1, 2"
                ).fetchall()
            ]
            out["total"] = sum(item["count"] for item in out["levels"])

            row = con.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN schema_ok THEN 1 ELSE 0 END) AS valid,
                    COUNT(schema_ok) AS with_schema,
                    SUM(CASE WHEN first_pass THEN 1 ELSE 0 END) AS first_ok,
                    COUNT(first_pass) AS with_first,
                    AVG(latency_ms) AS avg_ms,
                    quantile_cont(latency_ms, 0.95) AS p95_ms
                FROM ai_calls
                """
            ).fetchone()
            total, valid, with_schema, first_ok, with_first, avg_ms, p95_ms = row
            if with_schema:
                out["schema_valid_pct"] = round(100.0 * (valid or 0) / with_schema, 2)
            if with_first:
                out["first_pass_pct"] = round(100.0 * (first_ok or 0) / with_first, 2)
            out["avg_ms"] = round(avg_ms, 1) if avg_ms is not None else None
            out["p95_ms"] = round(p95_ms, 1) if p95_ms is not None else None
        finally:
            con.close()
    except Exception as e:
        # Таблиці може ще не бути (міграція не застосована) — це не збій
        logger.debug(f"ai_calls: агрегація недоступна ({e})")
    return out


def refresh_ai_metrics() -> dict:
    """Оновлює Prometheus-манометри з ai_calls і повертає агрегати для логування."""
    data = collect_ai_metrics()

    # Скидаємо попередні значення, щоб рівні, які зникли, не «зависали»
    AI_CALLS_BY_LEVEL.clear()
    for item in data["levels"]:
        AI_CALLS_BY_LEVEL.labels(provider=item["provider"], status=item["status"]).set(item["count"])

    AI_SCHEMA_VALID_PCT.set(data["schema_valid_pct"] or 0.0)
    AI_FIRST_PASS_PCT.set(data["first_pass_pct"] or 0.0)
    AI_LATENCY_P95_MS.set(data["p95_ms"] or 0.0)
    AI_LATENCY_AVG_MS.set(data["avg_ms"] or 0.0)
    return data
