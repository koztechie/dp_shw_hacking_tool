import time
from functools import wraps

from prometheus_client import Counter, Gauge, Histogram
# Re-export для /metrics: хендлер у src/api/main.py імпортує їх звідси
# (до етапу 15 цього імпорту не існувало → /metrics віддавав 500).
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest  # noqa: F401

# Метрики
REQUEST_COUNT = Counter(
    'dp_shw_requests_total',
    'Total number of requests',
    ['method', 'endpoint', 'status']
)

REQUEST_DURATION = Histogram(
    'dp_shw_request_duration_seconds',
    'Request duration in seconds',
    ['method', 'endpoint']
)

DATABASE_CONNECTIONS = Gauge(
    'dp_shw_database_connections_active',
    'Number of active database connections'
)

ML_PREDICTIONS = Counter(
    'dp_shw_ml_predictions_total',
    'Total number of ML predictions'
)

AI_API_CALLS = Counter(
    'dp_shw_ai_api_calls_total',
    'Total number of AI API calls',
    ['model', 'status']
)

# ── Спостережуваність каскаду ШІ (етап 15 PLAN_64) ─────────────────────
# Усі значення БЕРУТЬСЯ з таблиці ai_calls при кожному скрейпі /metrics:
# переживають перезапуск процесу і не розходяться з БД (одне джерело правди).
AI_CALLS_BY_LEVEL = Gauge(
    'dp_shw_ai_calls',
    'AI calls recorded in DB (ai_calls) by cascade level and status',
    ['provider', 'status']
)
AI_SCHEMA_VALID_PCT = Gauge(
    'dp_shw_ai_schema_valid_percent',
    'Percent of AI responses that passed JSON-schema validation'
)
AI_FIRST_PASS_PCT = Gauge(
    'dp_shw_ai_first_pass_percent',
    'Percent of AI responses valid on the first attempt (no schema retries)'
)
AI_LATENCY_P95_MS = Gauge(
    'dp_shw_ai_latency_p95_ms',
    'p95 latency of AI calls in milliseconds (from ai_calls table)'
)
AI_LATENCY_AVG_MS = Gauge(
    'dp_shw_ai_latency_avg_ms',
    'Average latency of AI calls in milliseconds (from ai_calls table)'
)

MEMORY_USAGE = Gauge(
    'dp_shw_memory_usage_percent',
    'Current memory usage percentage'
)

def track_metrics(method: str, endpoint: str):
    """Декоратор для автоматичного трекингу метрик."""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            start_time = time.time()
            status = "success"

            try:
                result = await func(*args, **kwargs)
                return result
            except Exception:
                status = "error"
                raise
            finally:
                duration = time.time() - start_time
                REQUEST_COUNT.labels(method=method, endpoint=endpoint, status=status).inc()
                REQUEST_DURATION.labels(method=method, endpoint=endpoint).observe(duration)

        return wrapper
    return decorator
