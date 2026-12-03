from src.db import get_connection
import time as _time
from fastapi import APIRouter, Request, BackgroundTasks, Form, Depends
from fastapi.responses import HTMLResponse, JSONResponse
from src.api.core import (
    templates,
    limiter,
    verify_local_access,
    get_workflow_context,
    PROJECT_ROOT,
)
from src.ui.i18n.system import t
from src.logger import logger
# Етап 34 PLAN_64: ті самі метрики, що й на dashboard — щоб попередження
# про калібрування/мало даних було й тут, де користувач бачить `%`.
# У evaluate_model, а не в src.api.main — інакше циклічний імпорт.
from src.ml.evaluate_model import format_metrics_for_ui  # noqa: E402
from config.settings import DB_PATH, SETTINGS
from pathlib import Path
import json
import contextlib

router = APIRouter()


@router.get("/ideas/{prediction_id}", response_class=HTMLResponse)
async def ideas_page(request: Request, prediction_id: str):
    try:
        import duckdb

        con = get_connection(read_only=True)
        row = con.execute(
            "SELECT hackathon_url, idea_1_description, idea_2_description, idea_3_description FROM predictions WHERE id = ?",
            [prediction_id],
        ).fetchone()
    except Exception as e:
        logger.error(f"Помилка зчитування передбачень: {e}")
        return HTMLResponse(f"Помилка бази даних: {e}", status_code=500)
    finally:
        if "con" in locals():
            con.close()

    if not row:
        return HTMLResponse("Передбачення не знайдено (404)", status_code=404)

    def safe_parse(json_str):
        try:
            return json.loads(json_str) if json_str else {}
        except Exception:
            return {}

    ideas = [safe_parse(row[1]), safe_parse(row[2]), safe_parse(row[3])]
    valid_ideas = [i for i in ideas if i and "title" in i]
    workflow = get_workflow_context("/ideas", prediction_id)
    return templates.TemplateResponse(
        request=request,
        name="ideas.html",
        context={
            "prediction_id": prediction_id,
            "ideas": valid_ideas,
            "hackathon_url": row[0],
            "workflow": workflow,
            # Етап 34: пороги чесності для відсотка (див. ideas.html)
            "ml_metrics": format_metrics_for_ui(),
            "t": t,
        },
    )


@router.post("/techspec/{prediction_id}/{idea_index}")
@limiter.limit("5/minute")
async def get_techspec(request: Request, prediction_id: str, idea_index: int):
    try:
        import duckdb

        con = get_connection(read_only=True)
        row = con.execute(
            "SELECT hackathon_url FROM predictions WHERE id = ?", [prediction_id]
        ).fetchone()
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        if "con" in locals():
            con.close()

    from src.analyzer.techspec_pipeline import generate_and_save_techspec

    techspec = generate_and_save_techspec(
        prediction_id, idea_index, row[0] if row else ""
    )
    if "error" in techspec:
        return JSONResponse({"error": techspec["error"]}, status_code=500)
    return JSONResponse(techspec)


@router.get("/techspec/{prediction_id}", response_class=HTMLResponse)
async def techspec_page(request: Request, prediction_id: str):
    try:
        import duckdb

        con = get_connection(read_only=True)
        row = con.execute(
            "SELECT techspec, selected_idea FROM predictions WHERE id = ?",
            [prediction_id],
        ).fetchone()
    except Exception as e:
        return HTMLResponse(f"Помилка БД: {e}", status_code=500)
    finally:
        if "con" in locals():
            con.close()

    techspec = json.loads(row[0]) if row and row[0] else {}
    workflow = get_workflow_context("/techspec", prediction_id)
    return templates.TemplateResponse(
        request=request,
        name="techspec.html",
        context={
            "techspec": techspec,
            "selected_idea": row[1] if row else None,
            "workflow": workflow,
            "t": t,
        },
    )


@router.get("/history", response_class=HTMLResponse)
async def history_page(request: Request, page: int = 1, limit: int = 50):
    page = max(1, min(page, 100))
    limit = max(10, min(limit, 100))
    offset = (page - 1) * limit
    predictions = []
    try:
        import duckdb
        import pandas as pd

        con = get_connection(read_only=True)
        df = con.execute(
            "SELECT p.id, p.hackathon_url, strftime('%Y-%m-%d %H:%M', p.generated_at) as gen_date, p.idea_1_title, p.idea_1_score, p.selected_idea, f.won as feedback_won FROM predictions p LEFT JOIN feedback f ON p.id = f.prediction_id ORDER BY p.generated_at DESC LIMIT ? OFFSET ?",
            [limit, offset],
        ).fetchdf()
        records = df.to_dict("records")
        for r in records:
            r["feedback_won"] = (
                None if pd.isna(r.get("feedback_won")) else bool(r.get("feedback_won"))
            )
        predictions = records
    except Exception as e:
        logger.error(f"Помилка завантаження історії: {e}")
    finally:
        if "con" in locals():
            con.close()
    return templates.TemplateResponse(
        request=request,
        name="history.html",
        context={"predictions": predictions, "page": page, "limit": limit, "t": t},
    )


@router.delete("/history/all")
@limiter.limit("5/minute")
async def delete_all_history(request: Request):
    try:
        import duckdb

        con = get_connection(read_only=False)
        con.execute("DELETE FROM feedback")
        con.execute("DELETE FROM predictions")
        con.close()
        return JSONResponse({"status": "success"})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@router.delete("/history/{prediction_id}")
@limiter.limit("20/minute")
async def delete_history_item(request: Request, prediction_id: str):
    try:
        import duckdb

        con = get_connection(read_only=False)
        con.execute("DELETE FROM feedback WHERE prediction_id = ?", [prediction_id])
        con.execute("DELETE FROM predictions WHERE id = ?", [prediction_id])
        con.close()
        return JSONResponse({"status": "success"})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@router.get("/selector", response_class=HTMLResponse)
async def hackathon_selector_page(request: Request):
    return templates.TemplateResponse(
        request=request, name="hackathon_selector.html", context={"t": t}
    )


@router.get("/api/hackathon/recommend")
@limiter.limit("10/minute")
async def recommend_hackathon(request: Request):
    try:
        from src.analyzer.hackathon_selector import get_best_hackathon_async

        result = await get_best_hackathon_async()
        if not result:
            return JSONResponse(
                {"error": "Не знайдено жодного відповідного хакатону."}, status_code=404
            )
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@router.get("/ml/retrain-check")
async def retrain_check():
    """Чи є готовність до перенавчання (етапи 33/36 PLAN_64).

    **Джерело рішення — `retrain_policy.assess_readiness`, а не `if` тут:**
    політика має бути тестованою без HTTP і без БД. Цей маршрут лише
    ЗБИРАЄ ФАКТИ (хакатони, feedback, час, дрейф) і віддає їх політиці.

    Три незалежні тригери (див. `src/ml/retrain_policy.py`):
      * немає моделі;
      * назбиралось >= 10 нових фактів `feedback` АБО минуло >= 14 днів
        (до етапа 36 `feedback` НЕ враховувався взагалі — система не
        вчилась з реальних результатів);
      * виявлено дрейф (PSI > 0.2) — з ГОТОВИМ сповіщенням і пропозицією,
        а не лише `logger.info`.
    """
    from src.ml.drift_detector import assess_drift
    from src.ml.retrain_policy import (
        assess_readiness,
        count_new_feedback,
        format_readiness,
    )

    current_count = 0
    try:
        import duckdb

        con = get_connection(read_only=True)
        current_count = con.execute("SELECT COUNT(*) FROM hackathons").fetchone()[0]
    except Exception:
        pass
    finally:
        if "con" in locals():
            con.close()

    count_file = Path(SETTINGS.models_dir) / "last_train_count.txt"
    last_count = 0
    if count_file.exists():
        with contextlib.suppress(BaseException):
            last_count = int(count_file.read_text(encoding="utf-8").strip())

    has_model = (Path(SETTINGS.models_dir) / "best_model.pkl").exists()

    # Кулдаун: після тренування 10 хв не пропонуємо (інакше сторінка
    # одразу запропонувала б перенавчитись знову).
    cooldown_file = Path(SETTINGS.models_dir) / "last_train_time.txt"
    cooldown_active = False
    if cooldown_file.exists():
        with contextlib.suppress(BaseException):
            cooldown_active = (
                _time.time() - float(cooldown_file.read_text(encoding="utf-8").strip())
                < 600
            )

    # Факти (етап 36). `new_feedback = -1` означає «не вдалося виміряти» —
    # політика тоді НЕ використовує feedback-тригер (чесність: ми не
    # вигадуємо «0 фактів» на місці невідомості).
    new_feedback, days_since_train = count_new_feedback(SETTINGS.models_dir)
    drift_info = assess_drift()

    readiness = assess_readiness(
        has_model=has_model,
        new_feedback=new_feedback,
        days_since_train=days_since_train,
        drift=bool(drift_info.get("drifted")),
        new_hackathons=current_count - last_count,
    )

    # Кулдаун впливає ЛИШЕ на `suggest_retrain` (кнопку), а не на самі
    # факти: `readiness` показує правду про дані навіть у кулдауні, інакше
    # користувач не зрозумів би, ЧОМУ кнопка недоступна.
    suggest = bool(readiness["ready"]) and not cooldown_active

    return JSONResponse({
        "hackathons": current_count,
        "last_train_count": last_count,
        "suggest_retrain": suggest,
        "cooldown_active": cooldown_active,
        # ① Готовність: чесний перелік спрацювалих тригерів
        "readiness": readiness,
        "readiness_text": format_readiness(readiness),
        # ② Дрейф: число + готове сповіщення + готова пропозиція
        "drift": {
            "drifted": bool(drift_info.get("drifted")),
            "checked": bool(drift_info.get("checked")),
            "psi": drift_info.get("psi"),
            "psi_threshold": drift_info.get("psi_threshold"),
            "notification": drift_info.get("notification"),
            "proposal": drift_info.get("proposal"),
            "note": drift_info.get("note"),
        },
    })


def run_ml_pipeline():
    """Повний цикл: ознаки -> тренування -> мітки часу/кількості.

    Викликається у фоні (`BackgroundTasks`), тому його результат НЕ
    потрапляє у відповідь POST /ml/retrain — звіт там чесно є
    «останнім завершеним» (етап 35, крок ③).
    """
    try:
        from src.analyzer.batch_features import run_batch_feature_extraction
        from src.ml.train_ensemble import train_ensemble
        import duckdb

        run_batch_feature_extraction()
        train_ensemble()
        con = get_connection(read_only=True)
        current_count = con.execute("SELECT COUNT(*) FROM hackathons").fetchone()[0]
        con.close()
        count_file = Path(SETTINGS.models_dir) / "last_train_count.txt"
        count_file.parent.mkdir(parents=True, exist_ok=True)
        count_file.write_text(str(current_count), encoding="utf-8")
        # Мітка часу — нею користується політика перенавчання (етап 36):
        # «минуло 14 днів?» і «скільки фактів feedback ПІСЛЯ тренування?»
        (Path(SETTINGS.models_dir) / "last_train_time.txt").write_text(
            str(_time.time()), encoding="utf-8"
        )
    except Exception as e:
        logger.error(f"Помилка MLOps пайплайну: {e}")


@router.post("/ml/retrain", dependencies=[Depends(verify_local_access)])
@limiter.limit("2/minute")
async def retrain_model(request: Request, background_tasks: BackgroundTasks):
    """Запускає перенавчання і повертає ЗВІТ про останнє рішення (етап 35).

    **Чому `report` — це останній ЗАВЕРШЕНИЙ звіт, а не поточний:**
    навчання йде у фоні (`BackgroundTasks`), і за секунду після POST
    моделі ще не існує. Відповідати «чемпіон» до того, як гейт ухвалив
    рішення, було б брехнею — саме той тип неправди, якого уникає весь
    етап. Тому `report` чесно містить попередній результат, а `report_url`
    веде туди, де з'явиться поточний.

    Три можливі `outcome`: **чемпіон** / **чемпіон збережений** / **відкат**
    (див. `champion.read_retrain_report`).
    """
    from src.ml.champion import read_retrain_report

    background_tasks.add_task(run_ml_pipeline)
    return JSONResponse({
        "status": "retraining started",
        "report": read_retrain_report(SETTINGS.models_dir),
        "report_note": "останній завершений звіт; поточний запуск ще триває",
        "report_url": "/ml/retrain-report",
    })


@router.get("/ml/retrain-report")
async def retrain_report():
    """Останнє рішення щодо моделі: «чемпіон» / «чемпіон збережений» / «відкат»."""
    from src.ml.champion import read_retrain_report

    return JSONResponse({"report": read_retrain_report(SETTINGS.models_dir)})


@router.get("/ml/evolution")
async def ml_evolution():
    from src.analyzer.evolution_engine import analyze_system_performance

    return JSONResponse(analyze_system_performance())


@router.post("/feedback/{prediction_id}", dependencies=[Depends(verify_local_access)])
async def submit_feedback(
    prediction_id: str,
    background_tasks: BackgroundTasks,
    won: bool = Form(...),
    actual_place: int = Form(0),
):
    try:
        import duckdb

        con = get_connection(read_only=False)
        if not con.execute(
            "SELECT id FROM predictions WHERE id = ?", [prediction_id]
        ).fetchone():
            return JSONResponse(
                {"status": "error", "error": "Prediction not found"}, status_code=404
            )
        con.execute(
            "INSERT INTO feedback VALUES (?, ?, ?, current_timestamp)",
            [prediction_id, won, actual_place],
        )
        con.commit()
        from src.analyzer.evolution_engine import trigger_auto_evolution_check

        background_tasks.add_task(trigger_auto_evolution_check)
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)}, status_code=500)
    finally:
        if "con" in locals():
            con.close()
    return JSONResponse({"status": "success"})


@router.post("/generate_assets/{prediction_id}")
async def generate_assets(prediction_id: str):
    try:
        import duckdb

        con = get_connection(read_only=True)
        row = con.execute(
            "SELECT techspec FROM predictions WHERE id = ?", [prediction_id]
        ).fetchone()
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        if "con" in locals():
            con.close()
    if not row or not row[0]:
        return JSONResponse({"error": "TechSpec not found."}, status_code=404)
    try:
        from src.analyzer.assets_generator import generate_project_assets

        return JSONResponse(generate_project_assets(json.loads(row[0])))
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
