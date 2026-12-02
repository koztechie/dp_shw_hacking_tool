from src.db import get_connection
import shutil
import asyncio
import contextlib
import os
import signal
import sys
import uuid
import traceback
from contextlib import asynccontextmanager
from datetime import datetime

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.core import PROJECT_ROOT, STATIC_DIR, templates, limiter, AppState
from src.api.middleware import setup_middlewares
from src.api.routes_training import router as training_router
from src.api.routes_analyze import router as analyze_router
from src.api.routes_ml import router as ml_router
from config.settings import DB_PATH
from src.logger import logger
import duckdb
from slowapi.errors import RateLimitExceeded
from src.ui.i18n.system import t

shutdown_event = asyncio.Event()




def _graceful_shutdown(signum, frame):
    logger.info(f"🛑 Отримано сигнал {signum}, graceful shutdown...")
    from src.db import DuckDBPool
    DuckDBPool.shutdown()
    shutdown_event.set()
    sys.exit(0)

signal.signal(signal.SIGTERM, _graceful_shutdown)
signal.signal(signal.SIGINT, _graceful_shutdown)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 FastAPI запускається...")
    try:
        from src.db import init_db

        init_db()
        logger.info("✅ База даних ініціалізована")
    except Exception as e:
        logger.error(f"❌ Помилка ініціалізації БД: {e}")
        # Не падати — сервер може працювати в degraded mode
    
    yield
    
    logger.info("🛑 Отримано сигнал завершення. Чекаємо на фонові задачі...")
    shutdown_event.set()
    await asyncio.sleep(2)
    
    # --- Shutdown (КРИТИЧНО!) ---
    try:
        from src.db import DuckDBPool
        DuckDBPool.shutdown()  # Закрити ВСІ з'єднання пулу
        logger.info("🛑 З'єднання БД закрито")
    except Exception as e:
        logger.warning(f"Помилка при закритті БД: {e}")
        
    logger.info("✅ Завершення роботи.")


app = FastAPI(title="DP_SHW_Hacking_Tool", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://localhost:3000",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=[
        "Content-Type",
        "Authorization",
        "Accept",
        "Origin",
        "X-Requested-With",
    ],
    max_age=600,
)

setup_middlewares(app)
app.state.limiter = limiter


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    error_id = str(uuid.uuid4())[:8]
    logger.error(
        f"🚨 Unhandled Exception (ID: {error_id}) at {request.url.path}: {exc}"
    )
    try:
        import sentry_sdk

        sentry_sdk.capture_exception(exc)
    except ImportError:
        pass

    is_dev = os.getenv("ENV", "production") == "development"
    if is_dev:
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "error": str(exc),
                "error_id": error_id,
                "debug": traceback.format_exc(),
            },
        )
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "error": f"Внутрішня помилка сервера. Зверніться до адміністратора. (Код: {error_id})",
        },
    )


@app.exception_handler(RateLimitExceeded)
async def custom_rate_limit_handler(request: Request, exc: RateLimitExceeded):
    logger.warning(
        f"🛡️ Rate limit exceeded for {request.client.host} on {request.url.path}"
    )
    return JSONResponse(
        status_code=429,
        content={
            "status": "error",
            "error": "Занадто багато запитів. Будь ласка, зачекайте.",
        },
    )


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Register Blueprints / Routers
app.include_router(training_router)
app.include_router(analyze_router)
app.include_router(ml_router)


@app.get("/ping")
async def ping():
    return {"status": "ok", "message": "FastAPI is running!"}


def _ml_metrics() -> dict:
    """Реальні ML-метрики для dashboard (етап 33 PLAN_64).

    **Навіщо замість хардкоду:** до етапа тут стояли зафіксовані
    «ідеальні» числа PR-AUC/F1/drift — яких НЕ існувало: активної моделі
    не було з етапа 27, а UI показував вигадані відсотки.
    Неправда в UI = довіра, яку неможливо відновити.

    Тепер значення читаються з того самого `metrics_history.jsonl`, що й
    `docs/MODEL_CARD.md` — одне джерело правди для dashboard і документа.

    Якщо файлу немає (свіжий клон, CI — `data/` у `.gitignore`), показуємо
    чесне «—», а не вигадане число: відсутність даних не має виглядати як
    результат.
    """
    from src.ml.evaluate_model import read_latest_metrics

    m = read_latest_metrics()
    if not m:
        return {
            "pr_auc": "—",
            "f1": "—",
            "recall_at_3": "—",
            "drift": "—",
            "version": "—",
            "model": "—",
            "updated": "—",
            "note": "метрики ще не обчислено (запустіть "
                    "`python -m src.ml.evaluate_model`)",
        }

    # Drift: детектор чіпає БД, тож обгортаємо — поломка детектора не
    # має ламати весь dashboard (антикрихкість: деградація одного
    # компонента не поширюється на весь запит).
    try:
        from src.ml.drift_detector import detect_drift

        drift = "так" if detect_drift() else "ні"
    except Exception as e:
        logger.warning(f"Перевірка drift недоступна: {e}")
        drift = "невідомо"

    try:
        import sklearn

        version = sklearn.__version__
    except Exception:
        version = "?"

    return {
        "pr_auc": f"{float(m.get('pr_auc', 0)):.3f}",
        "f1": f"{float(m.get('f1_score', 0)):.3f}",
        "recall_at_3": f"{float(m.get('recall_at_3', 0)):.3f}",
        "drift": drift,
        "version": version,
        "model": str(m.get("model", "?")),
        "updated": str(m.get("timestamp", ""))[:10],
        "note": None,
    }


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    onboarding_flag = PROJECT_ROOT / "data" / ".onboarding_completed"
    if not onboarding_flag.exists():
        return templates.TemplateResponse(
            request=request, name="onboarding.html", context={"t": t}
        )

    stats = {
        "hackathons": 0,
        "projects": 0,
        "winners": 0,
        "predictions": 0,
        "error": None,
        "win_rate": 24,
        "freshness": "fresh",
        "last_updated": datetime.now().strftime("%H:%M:%S"),
        "hackathons_trend": [10, 25, 20, 40, 55, 50, 75],
        "projects_trend": [5, 12, 10, 22, 35, 30, 45],
        # Етап 33: реальні метрики з metrics_history.jsonl, а не хардкод.
        # Див. `_ml_metrics()` — там же чесне «—» при відсутності даних.
        "ml_metrics": _ml_metrics(),
    }
    try:
        import duckdb

        con = get_connection(read_only=True)
        stats["hackathons"] = con.execute("SELECT COUNT(*) FROM hackathons").fetchone()[
            0
        ]
        stats["projects"] = con.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        stats["winners"] = con.execute(
            "SELECT COUNT(*) FROM projects WHERE is_winner=TRUE"
        ).fetchone()[0]
        if stats["projects"] > 0:
            stats["win_rate"] = int((stats["winners"] / stats["projects"]) * 100)
        AppState.set_count(stats["hackathons"])
        with contextlib.suppress(Exception):
            stats["predictions"] = con.execute(
                "SELECT COUNT(*) FROM predictions"
            ).fetchone()[0]
    except Exception as e:
        stats["error"] = str(e)
        stats["hackathons"] = AppState.get_count()
    finally:
        if "con" in locals():
            con.close()
    return templates.TemplateResponse(
        request=request, name="index.html", context={"stats": stats, "t": t}
    )


@app.get("/api/csrf-token")
async def get_csrf_token():
    """Віддає CSRF-токен для браузера (етап 7 PLAN_64).

    Токен = HMAC(CSRF_SECRET, "local:<година>") — той самий, який перевіряє
    `csrf_protection_middleware`. Сам секрет НЕ віддається: він лише підписує
    повідомлення, тож витік токена не дає змоги підробити майбутні токени
    після зміни години. Часове вікно 1 год → «старіння» без сесій.

    Раніше цей маршрут падав з `Unhandled Exception 'NoneType' object is not
    callable` (логи 29.07): він імпортував `_generate_csrf_token` з модуля,
    де тієї функції не було (розсинхрон гілок). Тепер функція визначена на
    рівні модуля `src/api/middleware`, а маршрут має тест
    `tests/integration/test_csrf_protection.py::test_csrf_token_endpoint`.
    """
    from config.settings import SETTINGS
    from src.api.middleware import _generate_csrf_token

    secret = SETTINGS.csrf_secret or os.getenv("CSRF_SECRET")
    if not secret or secret == "your_random_secret_min_32_chars":
        env = os.getenv("ENV", "production").lower()
        if env in ("testing", "test", "ci"):
            secret = "ci-test-csrf-secret-not-for-prod-use"
        else:
            return JSONResponse(
                {"status": "error", "error": "Server misconfiguration: CSRF_SECRET not set."},
                status_code=503,
            )

    token = _generate_csrf_token(secret)
    return {"csrf_token": token, "header": "X-CSRF-Token", "ttl_seconds": 3600}


@app.post("/onboarding/complete")
@limiter.limit("10/minute")
async def complete_onboarding(request: Request):
    flag = PROJECT_ROOT / "data" / ".onboarding_completed"
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.touch()
    return JSONResponse({"status": "success"})


@app.post("/cache/clear")
async def clear_cache():
    try:
        from config.settings import SETTINGS

        # Шлях — з SETTINGS (етап 12 PLAN_64): у тестах він перенаправляється,
        # інакше цей ендпоінт видаляв би виробничий кеш під час прогонів.
        cache_dir = str(SETTINGS.cache_dir)
        if os.path.isdir(cache_dir):
            for filename in os.listdir(cache_dir):
                file_path = os.path.join(cache_dir, filename)
                try:
                    if os.path.isfile(file_path) or os.path.islink(file_path):
                        os.unlink(file_path)
                    elif os.path.isdir(file_path):
                        shutil.rmtree(file_path)
                except Exception:
                    pass
        return JSONResponse({"status": "success", "message": "Кеш успішно очищено!"})
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500)


@app.get("/health")
@limiter.limit("60/minute")
async def health(request: Request):
    health_status = {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        # Етап 28: окреме поле для UI (етап 50 показує «Модель не навчена»).
        # Початкове значення False — якщо перевірка моделі впаде, ми не можемо
        # стверджувати, що модель навчена.
        "is_trained": False,
        "components": {
            "database": {"status": "unknown"},
            "ml_model": {"status": "unknown"},
            "ai_api": {"status": "unknown"},
            "disk_space": {"status": "unknown"},
            "memory": {"status": "unknown"},
            "cpu": {"status": "unknown"},
        },
        "metrics": {"hackathons": 0, "projects": 0, "predictions": 0},
    }
    critical_failures = []
    # Компоненти, що ПРАЦЮЮТЬ, але гірше за очікуване (наприклад, «стара
    # модель»). Вони НЕ дають 503, але піднімають загальний статус до
    # `degraded` — щоб моніторинг бачив розбіжність, а не «ok».
    degraded_components = []

    try:
        con = get_connection(read_only=True)
        health_status["metrics"]["hackathons"] = con.execute(
            "SELECT COUNT(*) FROM hackathons"
        ).fetchone()[0]
        health_status["metrics"]["projects"] = con.execute(
            "SELECT COUNT(*) FROM projects"
        ).fetchone()[0]
        health_status["metrics"]["predictions"] = con.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()[0]
        con.execute("SELECT 1")
        health_status["components"]["database"] = {
            "status": "ok",
            "details": health_status["metrics"],
        }
        con.close()
    except Exception as e:
        health_status["components"]["database"] = {
            "status": "error",
            "details": {"error": str(e)},
        }
        critical_failures.append("database")

    # Перевірка моделі (етап 28) — `check_model_health` робить ТРИ шари:
    # файли (етап 27) + ФАКТИЧНИЙ predict на мікро-тензорі + звірку
    # `feature_names` із `ML_FEATURES`. Раніше /health міг сказати «ok»,
    # бо дивився лише на наявність валідного файлу — а модель може
    # вантажитись і падати на прогнозі. Неправдивий health-check гірший
    # за його відсутність, тому далі ЛИШЕ чесні статуси.
    #
    #   ok         усі три шари пройдені                      -> 200
    #   degraded   стара модель (інші ознаки): працює, але    -> 200 + загальний
    #              не бачить нових колонок                      статус degraded
    #   untrained  моделі немає — плановий стан до етапа 31    -> 200
    #   error      артефакт Є, але битий/не вміє прогнозувати  -> 503
    try:
        from config.settings import SETTINGS
        from src.ml.predictor import check_model_health

        mh = check_model_health(SETTINGS.models_dir)
    except Exception as e:
        mh = {"status": "error", "is_trained": False, "probe": None,
              "problems": [f"{type(e).__name__}: {e}"], "artifacts": {}}

    # `is_trained` — окреме булеве поле для UI (етап 50 показує
    # «Модель не навчена»). Воно НЕ дублює критичність: `false` відповідає
    # на питання «чи є працююча модель», а не «чи зламаний сервіс».
    health_status["is_trained"] = bool(mh.get("is_trained"))

    ml_status = mh["status"]
    ml_details = {"problems": mh.get("problems") or [], "hint": None}
    if mh.get("probe"):
        ml_details.update(mh["probe"])
    art = (mh.get("artifacts") or {}).get("best_model.pkl") or {}
    if art:
        ml_details["size_mb"] = round(art.get("size", 0) / (1024 * 1024), 2)
        ml_details["signature"] = art.get("signature")
    if ml_status == "untrained":
        ml_details["hint"] = (
            "scripts/verify_models.py --require-model — для гейту, де модель "
            "обов'язкова; навчання: етап 31 PLAN_64"
        )

    health_status["components"]["ml_model"] = {
        "status": ml_status,
        "details": ml_details,
    }

    # КРИТИЧНО лишається ЛИШЕ `error` (артефакт є, але він битий).
    # `untrained` і `degraded` — не критичні: сервіс працює, і ховати їх за
    # 503 означало б хибне «здоров'я» (саме так F10 видавав 503 на заглушці).
    if ml_status == "error":
        critical_failures.append("ml_model")
    elif ml_status == "degraded":
        degraded_components.append("ml_model")

    try:
        import httpx
        from config.settings import MIMO_API_KEY, MIMO_BASE_URL

        start_time = datetime.now()
        r = httpx.get(
            f"{MIMO_BASE_URL}/models",
            headers={"Authorization": f"Bearer {MIMO_API_KEY}"},
            timeout=5.0,
        )
        response_time_ms = int((datetime.now() - start_time).total_seconds() * 1000)
        health_status["components"]["ai_api"] = {
            "status": "ok" if r.status_code == 200 else "degraded",
            "details": {
                "response_time_ms": response_time_ms,
                "status_code": r.status_code,
            },
        }
    except Exception as e:
        health_status["components"]["ai_api"] = {
            "status": "unreachable",
            "details": {"error": str(e)},
        }

    try:
        import psutil

        disk_usage = psutil.disk_usage(str(PROJECT_ROOT))
        health_status["components"]["disk_space"] = {
            "status": "ok"
            if disk_usage.percent < 80
            else ("warning" if disk_usage.percent < 90 else "critical"),
            "details": {
                "used_percent": round(disk_usage.percent, 1),
                "free_gb": round(disk_usage.free / (1024**3), 2),
            },
        }
        if disk_usage.percent >= 90:
            critical_failures.append("disk_space")

        mem_usage = psutil.virtual_memory()
        health_status["components"]["memory"] = {
            "status": "ok"
            if mem_usage.percent < 80
            else ("warning" if mem_usage.percent < 90 else "critical"),
            "details": {
                "used_percent": round(mem_usage.percent, 1),
                "available_mb": round(mem_usage.available / (1024**2), 2),
            },
        }
        if mem_usage.percent >= 90:
            critical_failures.append("memory")

        cpu_percent = psutil.cpu_percent(interval=0.1)
        health_status["components"]["cpu"] = {
            "status": "ok"
            if cpu_percent < 85
            else ("warning" if cpu_percent <= 95 else "degraded"),
            "details": {"used_percent": cpu_percent},
        }
    except Exception as e:
        logger.error(f"Health stats error: {e}")

    if critical_failures:
        health_status["status"] = (
            "critical"
            if any(f in critical_failures for f in ["database", "ml_model", "memory"])
            else "degraded"
        )
        health_status["critical_failures"] = critical_failures
    elif degraded_components:
        # Немає аварій, але є компоненти, що працюють гірше за очікуване
        # (наприклад, «стара модель»). 503 тут БУВ би неправдою: сервіс
        # відповідає, БД працює, прогнози ідуть — просто не на всіх ознаках.
        health_status["status"] = "degraded"
        health_status["degraded_components"] = degraded_components

    return JSONResponse(
        health_status, status_code=503 if health_status["status"] == "critical" else 200
    )


@app.get("/metrics")
async def metrics():
    from src.utils.metrics import CONTENT_TYPE_LATEST, MEMORY_USAGE, generate_latest
    import psutil

    with contextlib.suppress(Exception):
        MEMORY_USAGE.set(psutil.virtual_memory().percent)

    # Метрики ШІ — з таблиці ai_calls, єдиного джерела правди (етап 15 PLAN_64):
    # використання рівнів каскаду, % валідності JSON, p95/avg латентність.
    from src.analyzer.ai_metrics import refresh_ai_metrics

    with contextlib.suppress(Exception):
        refresh_ai_metrics()

    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    is_dev = os.getenv("DP_SHW_ENV", "production").lower() == "development"
    logger.info(f"Запуск FastAPI (env={'dev' if is_dev else 'production'})...")
    uvicorn.run(
        "src.api.main:app",
        host="127.0.0.1",
        port=int(os.getenv("PORT", 8000)),
        reload=is_dev,
        workers=1 if not is_dev else None,
    )
