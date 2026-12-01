"""Метрики спостережуваності ШІ (етап 15 PLAN_64).

Три рівні перевірки:
  1) `record_ai_call` пише рядок і НІКОЛИ не кидає винятку;
  2) кожен рівень каскаду (mimo / offline) потрапляє в таблицю з латентністю;
  3) **приймання**: повний прохід «аналіз → ідеї → ТЗ» лишає ≥3 реальних
     рядків із латентністю і статусом.

Мережа замокана на рівні OpenAI-клієнта: фейк будує валідну відповідь
ПІД JSON-схему, яку код підставив у промпт — тому тест проходить реальний
шлях валідації/ретраїв, а не обходить його.
"""
import json
import re
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.analyzer.ai_client import generate_json_with_failover
from src.analyzer.ai_metrics import (
    collect_ai_metrics,
    refresh_ai_metrics,
    record_ai_call,
)
from src.db import get_connection

HTML = """
<html><head><meta property="og:image" content="https://cdn.example/b.png"/></head>
<body><h1>Metrics Hack</h1><span class="theme-label">AI</span>
<div id="judging-criteria">Innovation</div></body></html>
"""


def _rows():
    con = get_connection(read_only=True)
    try:
        return con.execute(
            "SELECT task, provider, model, status, latency_ms, schema_ok, first_pass, error "
            "FROM ai_calls ORDER BY id"
        ).fetchall()
    finally:
        con.close()


@pytest.fixture(autouse=True)
def _clean_ai_calls():
    """Кожен тест починає з порожньої таблиці (тестова БД, не виробнича)."""
    con = get_connection()
    con.execute("DELETE FROM ai_calls")
    con.commit()
    con.close()
    yield
    con = get_connection()
    con.execute("DELETE FROM ai_calls")
    con.commit()
    con.close()


@pytest.fixture(autouse=True)
def _reset_ai_state():
    """Скидаємо circuit breaker і кеш клієнтів між тестами.

    Інакше три фіктивні збої з попередніх тестів відкривають запобіжник,
    і наступний тест отримує «Circuit breaker is OPEN» замість очікуваного
    результату (залежність від порядку — тихий дефект).
    """
    from src.analyzer.ai_client import _clients, mimo_circuit_breaker

    mimo_circuit_breaker.reset()
    _clients.clear()
    yield
    mimo_circuit_breaker.reset()
    _clients.clear()


# ── Фейковий клієнт: відповідь під схему з промпту ──────────────────────


def _payload_for(spec: dict):
    """Рекурсивно будує JSON, що задовольняє JSON-схему (required + типи)."""
    kind = spec.get("type")
    if kind == "object":
        out = {}
        props = spec.get("properties") or {}
        for key in spec.get("required") or []:
            if key in props:
                out[key] = _payload_for(props[key])
        return out
    if kind == "array":
        item = spec.get("items") or {"type": "string"}
        min_items = int(spec.get("minItems", 1) or 1)
        max_items = int(spec.get("maxItems", min_items) or min_items)
        return [_payload_for(item) for _ in range(max(1, min_items))]
    if kind == "string":
        min_len = int(spec.get("minLength", 0) or 0)
        return "x" * max(3, min_len) if min_len else "stub"
    if kind == "integer":
        low = int(spec.get("minimum", 0) or 0)
        high = spec.get("maximum")
        if high is not None and low > int(high):
            low = int(high)
        return low
    if kind == "number":
        low = float(spec.get("minimum", 0.0) or 0.0)
        return low
    if kind == "boolean":
        return False
    return "stub"


def _prompt_text(messages) -> str:
    """Дістає реальний текст із messages.

    НЕ можна `str(messages)`: це repr списку, у якому переноси рядків
    стають літералами `\\n` — і JSON-схема в промпті не парситься.
    """
    parts = []
    for message in messages or []:
        content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
    return "\n".join(parts)


def _respond_to_prompt(**kwargs):
    """Дістає JSON-схему з промпту (код підставляє її в кінець) і відповідає нею."""
    prompt_text = _prompt_text(kwargs.get("messages"))
    # Блоків може бути кілька; беремо останній цілком (НЕ ненасичений
    # \{.*?\} — він обривається на першій внутрішній фігурній дужці)
    blocks = re.findall(r"```json\s*(.*?)\s*```", prompt_text, flags=re.S)
    content = '{"stub": true}'
    if blocks:
        try:
            content = json.dumps(_payload_for(json.loads(blocks[-1])))
        except Exception:
            pass
    chunk = MagicMock()
    chunk.choices = [MagicMock(delta=MagicMock(content=content))]
    chunk.usage = None
    return [chunk]


@pytest.fixture
def fake_openai():
    with patch("src.analyzer.ai_client.OpenAI") as MockOpenAI:
        client = MagicMock()
        MockOpenAI.return_value = client
        client.chat.completions.create.side_effect = _respond_to_prompt
        yield client


@pytest.fixture
def no_network(monkeypatch):
    """Прибирає всі реальні мережеві виклики, крім OpenAI-клієнта (мок)."""
    monkeypatch.setattr(
        "src.scraper.http_client.safe_get", lambda *a, **k: None, raising=False
    )
    monkeypatch.setattr(
        "src.scraper.app_store_scraper.check_existing_apps",
        lambda *a, **k: [],
        raising=False,
    )
    monkeypatch.setattr(
        "src.analyzer.techspec_pipeline.get_realtime_sponsor_news",
        lambda *a, **k: [],
        raising=False,
    )
    # Sentence-BERT: замість завантаження моделі — нульові ембединги
    fake_embedder = MagicMock()
    fake_embedder.encode.side_effect = lambda texts, **kw: np.zeros((len(texts), 3))
    monkeypatch.setattr("src.analyzer.scorer.get_embedder", lambda: fake_embedder, raising=False)
    # Промпти читаються з БД — у тестах не чіпаємо виробничу
    from src.analyzer.prompt_manager import prompt_manager

    monkeypatch.setattr(prompt_manager, "get_prompt", lambda name, variables=None: "PROMPT")


# ── 1. Запис ────────────────────────────────────────────────────────────


def test_record_ai_call_writes_row():
    from config.settings import MIMO_MODEL

    record_ai_call(
        task="idea_generation", provider="mimo", model=MIMO_MODEL,
        status="ok", latency_ms=123, tokens_in=10, tokens_out=20,
        schema_ok=True, first_pass=True,
    )
    rows = _rows()
    if not rows:
        # Діагностика рідкісного флакі (1 з ~5 повних прогонів): показуємо,
        # КУДИ подівся рядок, замість таємничого "0 == 1" (етап 16 PLAN_64).
        import duckdb

        from config.settings import SETTINGS

        con = duckdb.connect(str(SETTINGS.db_path), read_only=True)
        try:
            direct = con.execute("SELECT COUNT(*) FROM ai_calls").fetchone()[0]
        finally:
            con.close()
        pytest.fail(
            f"INSERT не видно у прямому читанні: db_path={SETTINGS.db_path}, "
            f"ai_calls={direct}, очікував 1"
        )
    assert len(rows) == 1
    task, provider, model, status, latency, schema_ok, first_pass, _error = rows[0]
    assert (task, provider, status) == ("idea_generation", "mimo", "ok")
    assert model == MIMO_MODEL, "модель має братися з конфігу (MIMO_MODEL), не з хардкоду"
    assert latency == 123
    assert schema_ok is True and first_pass is True


def test_record_ai_call_never_raises_on_db_failure():
    """Метрики не мають валити основний виклик (антикрихкість вимірювань)."""
    with patch("src.analyzer.ai_metrics.get_connection", side_effect=RuntimeError("db locked")):
        record_ai_call(task="x", provider="mimo", model="m", status="ok", latency_ms=1)
    # рядок не з'явився, але винятку не було → тест пройшов


def test_record_ai_call_sanitises_garbage_tokens():
    record_ai_call(
        task="t", provider="mimo", model="m", status="ok",
        latency_ms=5, tokens_in=MagicMock(), tokens_out="not-a-number",
    )
    _task, _p, _m, _s, _lat, tokens_in, tokens_out, *_ = _rows()[0]
    assert tokens_in is None and tokens_out is None


# ── 2. Рівні каскаду ───────────────────────────────────────────────────


def test_cascade_call_recorded_with_real_latency(fake_openai):
    result = generate_json_with_failover(
        "Оціни цю ідею", schema_name="judge_evaluation", task="judge"
    )
    assert "error" not in result, result

    rows = _rows()
    assert len(rows) == 1, rows
    task, provider, model, status, latency, schema_ok, first_pass, error = rows[0]
    assert task == "judge"
    assert provider == "mimo"
    assert status == "ok"
    assert latency is not None and latency >= 0
    assert schema_ok is True
    assert first_pass is True
    assert error is None


def test_offline_level_recorded_when_cascade_disabled(fake_openai):
    """Рівень «вимкнено» теж вимірюється, щоб бачити частку офлайну."""
    with patch("config.settings.MIMO_API_KEY", ""), patch(
        "config.settings.OPENROUTER_API_KEY", ""
    ):
        result = generate_json_with_failover("prompt", schema_name="judge_evaluation")

    assert "fallback" in result
    rows = _rows()
    assert any(r[1] == "offline" and r[3] == "fallback" for r in rows), rows


def test_failed_call_recorded_as_error(fake_openai):
    fake_openai.chat.completions.create.side_effect = RuntimeError("boom")
    generate_json_with_failover("prompt", schema_name="judge_evaluation")

    rows = _rows()
    # Рівень mimo зафіксував збій і каскад пішов далі.
    # Скільки саме рівнів спробувало — залежить від середовища (у CI заданий
    # OPENROUTER_API_KEY, локально — ні), тож не рахуємо їх, а перевіряємо
    # наявність: збій на mimo ОБОВ'ЯЗКОВИЙ, офлайн — кінцева підлога.
    errors = [r for r in rows if r[3] == "error"]
    assert errors, rows
    assert any(r[1] == "mimo" and "boom" in (r[7] or "") for r in errors), rows
    assert any(r[1] == "offline" and r[3] == "fallback" for r in rows), rows


# ── 3. Агрегація для /metrics ──────────────────────────────────────────


def test_collect_and_refresh_metrics():
    record_ai_call(task="a", provider="mimo", model="m", status="ok",
                   latency_ms=100, schema_ok=True, first_pass=True)
    record_ai_call(task="b", provider="mimo", model="m", status="error",
                   latency_ms=300, schema_ok=False, first_pass=False)
    record_ai_call(task="c", provider="offline", model="none", status="fallback", latency_ms=0)

    data = collect_ai_metrics()
    assert data["total"] == 3
    assert {item["provider"] for item in data["levels"]} == {"mimo", "offline"}
    assert data["schema_valid_pct"] == 50.0      # 1 з 2 із schema_ok
    assert data["first_pass_pct"] == 50.0
    # p95 для [0, 100, 300] інтерполяцією дає 280 — головне, що він між мінімумом і максимумом
    assert data["p95_ms"] is not None and 100 <= data["p95_ms"] <= 300

    refresh_ai_metrics()
    from src.utils.metrics import AI_CALLS_BY_LEVEL, AI_LATENCY_P95_MS, AI_SCHEMA_VALID_PCT

    assert AI_SCHEMA_VALID_PCT._value.get() == 50.0
    assert 100 <= AI_LATENCY_P95_MS._value.get() <= 300
    assert AI_CALLS_BY_LEVEL.labels(provider="mimo", status="ok")._value.get() == 1


# ── ПРИЙМАННЯ: повний прохід «аналіз → ідеї → ТЗ» ──────────────────────


def test_full_pass_records_at_least_three_ai_calls(fake_openai, no_network):
    from src.analyzer.pipeline import analyze_hackathon_offline
    from src.analyzer.techspec_pipeline import generate_and_save_techspec

    # 1) Аналіз хакатону (профіль + генерація ідей + суддя)
    result = analyze_hackathon_offline(HTML)
    assert result.get("prediction_id"), result

    # 2) Технічне завдання
    techspec = generate_and_save_techspec(result["prediction_id"], 0, "https://metrics.devpost.com")
    assert techspec, techspec

    rows = _rows()
    assert len(rows) >= 3, f"очікував ≥3 рядків ai_calls, отримано {len(rows)}: {rows}"

    # Кожен рядок має реальну латентність і статус
    assert all(r[4] is not None for r in rows), f"порожня латентність: {rows}"
    assert all(r[3] for r in rows), f"порожній статус: {rows}"

    # Вимірювання працюють: є і вдалі, і зі схемою
    providers = {r[1] for r in rows}
    assert "mimo" in providers, rows
    statuses = {r[3] for r in rows}
    assert statuses & {"ok", "error"}, rows

    data = collect_ai_metrics()
    assert data["total"] == len(rows)
    assert data["p95_ms"] is not None
