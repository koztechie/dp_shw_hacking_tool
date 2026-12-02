from src.db import get_connection
from fastapi import APIRouter, Request, BackgroundTasks, Form, Depends
from fastapi.responses import HTMLResponse, JSONResponse
from src.api.core import templates, AppState, limiter, verify_local_access
from src.ui.i18n.system import t
from src.logger import logger
from config.settings import DB_PATH

import threading

router = APIRouter()

_ingestion_active = False
_ingestion_lock = threading.Lock()

@router.get("/training", response_class=HTMLResponse)
async def training_page(request: Request):
    try:
        import duckdb
        con = get_connection(read_only=True)
        count = con.execute("SELECT COUNT(*) FROM hackathons").fetchone()[0]
        AppState.set_count(count)
        con.close()
    except Exception as e:
        import traceback
        traceback.print_exc()
        logger.error(f"Error getting training stats: {e}")
        count = AppState.get_count()
    return templates.TemplateResponse(request=request, name="training.html", context={"t": t, "hackathons_collected": count})

@router.post("/training/start", dependencies=[Depends(verify_local_access)])
@limiter.limit("2/minute")
async def start_training(request: Request, background_tasks: BackgroundTasks, pages: int = Form(1)):
    global _ingestion_active

    if pages < 1:
        return JSONResponse({"status": "error", "error": "Кількість сторінок має бути більше 0"}, status_code=400)
    if pages > 10:
        return JSONResponse({"status": "error", "error": "Захист пам'яті: Максимум 10 сторінок для ручного збору."}, status_code=400)

    # Перевірка: чи вже запущено ingestion
    with _ingestion_lock:
        if _ingestion_active:
            return JSONResponse(
                {"status": "error", "error": "Збір даних вже запущено. Зачекайте."},
                status_code=409,
            )
        _ingestion_active = True

    # Перевірка RAM перед запуском
    from src.utils.memory_guard import memory_guard
    if not memory_guard.check_memory("Training Ingestion"):
        with _ingestion_lock:
            _ingestion_active = False
        return JSONResponse(
            {"status": "error", "error": "Недостатньо RAM для запуску збору."},
            status_code=503,
        )

    def _guarded_ingestion(pages_count: int):
        global _ingestion_active
        try:
            from src.scraper.orchestrator import run_full_ingestion
            run_full_ingestion(pages_count)
        except MemoryError:
            logger.critical("🚨 OOM під час ingestion! Задачу перервано.")
        except Exception as e:
            logger.error(f"Ingestion failed: {e}")
        finally:
            with _ingestion_lock:
                _ingestion_active = False
            import gc
            gc.collect()

    logger.info(f"Отримано запит на збір {pages} сторінок.")
    background_tasks.add_task(_guarded_ingestion, pages)
    return JSONResponse({"status": "started", "pages": pages})

@router.get("/training/status")
async def training_status():
    """Поточна позиція і ЦІЛЬ обсягу даних (етап 25 PLAN_64).

    Ключі `hackathons_collected` / `is_running` лишаються — їх споживає
    `src/ui/templates/training.html`. Додано лічильник «зібрано X,
    потрібно ще ~Y»: ціль походить з `config/data_target.py` (бутстрап
    PR-AUC, див. `docs/DATA_TARGET.md`), тому число-ціль і поточне значення
    завжди в одному місці.
    """
    from config.data_target import TARGET_PROJECTS

    hackathons = projects = positives = None
    con = None
    try:
        con = get_connection(read_only=True)
        hackathons = con.execute("SELECT COUNT(*) FROM hackathons").fetchone()[0]
        projects = con.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        positives = con.execute(
            "SELECT COUNT(*) FROM projects WHERE award_type IN ('grand','track')"
        ).fetchone()[0]
        AppState.set_count(hackathons)
    except Exception as e:
        import traceback
        traceback.print_exc()
        logger.error(f"Error in training_status: {e}")
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass

    if hackathons is None:
        hackathons = AppState.get_count()

    if projects is None:
        remaining = None
        target_reached = False
        message = "позицію не вдалося визначити (помилка читання БД)"
    else:
        remaining = max(0, TARGET_PROJECTS - projects)
        target_reached = projects >= TARGET_PROJECTS
        message = (f"зібрано {projects}, потрібно ще ~{remaining} "
                   f"(ціль {TARGET_PROJECTS} проєктів)")

    return JSONResponse({
        # ── сумісність з UI (training.html) ──
        "hackathons_collected": hackathons,
        "is_running": _ingestion_active,
        # ── лічильник цілі (етап 25) ──
        "projects_collected": projects,
        "positives": positives,
        "target_projects": TARGET_PROJECTS,
        "projects_remaining": remaining,
        "target_reached": target_reached,
        "message": message,
    })


# ─────────────────────────────────────────────────────────────
# Скидання навчальних даних (етап 5 PLAN_64)
# Раніше цей маршрут просто не існував: кнопка в training.html
# отримувала 404 і показувала «Помилка очищення БД.»
# ─────────────────────────────────────────────────────────────


async def _read_confirmation(request: Request):
    """Витягує `confirm` з JSON або форми; порожнє тіло -> None (без паніки)."""
    ctype = (request.headers.get("content-type") or "").lower()
    try:
        if "application/json" in ctype:
            body = await request.json()
            return body.get("confirm") if isinstance(body, dict) else None
        form = await request.form()
        return form.get("confirm")
    except Exception:
        return None


def _fresh_backup_exists(since_ts: float) -> bool:
    """Чи є свіжий стиснутий бекап (захист від незворотного видалення)."""
    from pathlib import Path as _Path
    backup_dir = _Path(DB_PATH).parent / "backups"
    for f in backup_dir.glob("dp_shw_*.duckdb.gz"):
        try:
            if f.stat().st_mtime >= since_ts:
                return True
        except OSError:
            continue
    return False


@router.post("/training/reset", dependencies=[Depends(verify_local_access)])
@limiter.limit("1/minute")
async def reset_training(request: Request):
    """Видаляє навчальні дані. П'ять запобіжників перед незворотною дією:

    1) localhost-only; 2) явне підтвердження `confirm=DELETE`;
    3) заборона під час запущеного збору; 4) резервна копія ПЕРЕД видаленням
    (без неї — відмова); 5) одна транзакція з rollback.
    """
    # 2) Підтвердження
    confirm = await _read_confirmation(request)
    if confirm != "DELETE":
        return JSONResponse({
            "status": "error",
            "error": "Підтвердження не отримано — дані НЕ видалено.",
            "hint": "Надішліть тіло запиту confirm=DELETE (кнопка в інтерфейсі робить це сама).",
        }, status_code=409)

    # 3) Не під час збору даних
    if _ingestion_active:
        return JSONResponse({
            "status": "error",
            "error": "Збір даних зараз працює — скидання заблоковано.",
            "hint": "Дочекайтеся завершення збору і повторіть.",
        }, status_code=409)

    # 4) Резервна копія перед незворотною дією
    import time
    from src.db_backup import backup_database
    started = time.time()
    try:
        backup_database()
    except Exception as e:
        logger.error(f"Скидання зупинено: не вдалося створити бекап: {e}")
        return JSONResponse({
            "status": "error",
            "error": "Не вдалося створити резервну копію — видалення скасовано.",
            "details": str(e)[:300],
        }, status_code=503)
    if not _fresh_backup_exists(started):
        return JSONResponse({
            "status": "error",
            "error": "Резервна копія не з'явилася — видалення скасовано.",
            "hint": "Перевірте диск (data/backups) і спробуйте ще раз.",
        }, status_code=503)

    # 5) Одна транзакція: перебудова таблиць (див. src/db.reset_training_tables —
    #    DuckDB 1.5.6 не вміє DELETE з таблиць із FK)
    from src.db import reset_training_tables
    con = get_connection()
    counts = {}
    try:
        con.execute("BEGIN TRANSACTION")
        counts = reset_training_tables(con)
        con.execute("COMMIT")
    except Exception as e:
        try:
            con.execute("ROLLBACK")
        except Exception:
            pass
        logger.error(f"Скидання відкочено через помилку: {e}")
        return JSONResponse({
            "status": "error",
            "error": "Не вдалося очистити дані — зміни відкочено, база ціла.",
            "details": str(e)[:300],
        }, status_code=500)
    finally:
        con.close()

    # Примусовий checkpoint: DDL летить у WAL, і без нього файл може не
    # відкритись під час аварійної зупинки (перевірено на практиці).
    try:
        c2 = get_connection()
        c2.execute("CHECKPOINT")
        c2.close()
    except Exception as e:
        logger.warning(f"CHECKPOINT після скидання не вдався (не критично): {e}")

    AppState.set_count(0)
    total = sum(counts.values())
    logger.warning(f"🧹 Скидання навчальних даних: видалено {total} рядків {counts}")
    return JSONResponse({
        "status": "reset",
        "deleted": counts,
        "total": total,
    })
