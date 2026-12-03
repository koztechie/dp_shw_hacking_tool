"""Тести сторінок і API `routes_ml` (етап 12 PLAN_64).

Покриття до етапу: 35.8% (ціль ≥60%). Тут — реальні сторінки на реальній
тестовій БД з посіяним прогнозом: ідеї, TechSpec, історія, видалення,
зворотний зв'язок, рекомендація хакатону, статус перенавчання.
Важкі листи (ШІ, навчання) замокані.
"""
import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


IDEA_JSON = json.dumps(
    {"title": "Smart Aid", "solution": "Helps clinics", "win_probability": 0.73},
    ensure_ascii=False,
)
TECHSPEC_JSON = json.dumps(
    {
        "project_name": "Smart Aid",
        "tagline": "Offline-first clinic assistant",
        "killer_feature": "Works without external APIs",
        "architecture": {
            "frontend": "HTML/Vanilla JS",
            "backend": "Python/FastAPI",
            "database": "SQLite",
            "ai_integration": "Mocked responses",
            "deployment": "Localhost",
        },
        "tech_stack": {
            "must_have": ["Python", "SQLite"],
            "nice_to_have": ["Redis"],
            "avoid": ["Microservices"],
        },
        "timeline_plan": {
            "phase_1_setup": "Repo and schema",
            "phase_2_core": "CRUD",
            "phase_3_integration": "UI",
            "phase_4_polish": "Tests",
            "phase_5_submission": "Devpost post",
        },
        "ux_design": {
            "color_palette": ["#000000", "#FFFFFF"],
            "typography": "System UI",
            "key_screens": ["Dashboard"],
            "wow_moment": "It runs",
        },
        "demo_script": "Start with the problem.",
        "antifragile_features": ["No external deps"],
        "judging_alignment": {
            "innovation": "Resilience",
            "technical": "Clean code",
            "impact": "Reliable",
            "presentation": "Quality",
        },
        "do_not": ["Do not rely on cloud"],
    },
    ensure_ascii=False,
)
PRED_ID = "routes-ml-test-pred"


@pytest.fixture
def seeded_prediction(test_db):
    """Посіяний прогноз у тестовій БД (створюється і чиститься цим же тестом)."""
    from src.db import get_connection

    con = get_connection()
    try:
        con.execute("DELETE FROM feedback WHERE prediction_id = ?", [PRED_ID])
        con.execute("DELETE FROM predictions WHERE id = ?", [PRED_ID])
        con.execute(
            """
            INSERT INTO predictions (
                id, hackathon_url, generated_at,
                idea_1_title, idea_1_description, idea_1_score,
                idea_2_title, idea_2_description, idea_2_score,
                idea_3_title, idea_3_description, idea_3_score,
                selected_idea, techspec
            ) VALUES (?, ?, current_timestamp, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                PRED_ID, "https://seeded.devpost.com",
                "Smart Aid", IDEA_JSON, 0.73,
                "Idea B", IDEA_JSON, 0.51,
                "Idea C", IDEA_JSON, 0.30,
                0, TECHSPEC_JSON,
            ],
        )
        con.commit()
    finally:
        con.close()
    yield PRED_ID
    con = get_connection()
    try:
        con.execute("DELETE FROM feedback WHERE prediction_id = ?", [PRED_ID])
        con.execute("DELETE FROM predictions WHERE id = ?", [PRED_ID])
        con.commit()
    finally:
        con.close()


@pytest.fixture
def client(test_db, mock_ml_model, test_data_dir):
    with patch("src.api.main.DB_PATH", test_db), patch(
        "src.api.main.PROJECT_ROOT", test_data_dir
    ):
        from src.api.main import app, limiter

        limiter.reset()
        c = TestClient(app, client=("127.0.0.1", 8000))
        c.headers.update({"X-API-Key": "test_api_key", "Origin": "http://127.0.0.1:8000"})
        yield c
        limiter.reset()


# ── Сторінки ────────────────────────────────────────────────────────────


def test_ideas_page_renders_seeded_ideas(client, seeded_prediction):
    resp = client.get(f"/ideas/{seeded_prediction}")
    assert resp.status_code == 200
    assert "Smart Aid" in resp.text


def test_ideas_page_unknown_id_is_404(client):
    resp = client.get("/ideas/no-such-prediction")
    assert resp.status_code == 404
    assert "не знайдено" in resp.text


def test_ideas_page_survives_broken_json(client, seeded_prediction):
    """Зіпсований JSON в описі ідеї не валить сторінку."""
    from src.db import get_connection

    con = get_connection()
    con.execute("UPDATE predictions SET idea_1_description = ? WHERE id = ?", ("{broken", PRED_ID))
    con.commit()
    con.close()

    resp = client.get(f"/ideas/{seeded_prediction}")
    assert resp.status_code == 200


def test_techspec_page_renders(client, seeded_prediction):
    resp = client.get(f"/techspec/{seeded_prediction}")
    assert resp.status_code == 200
    assert "setup" in resp.text


def test_history_page_lists_prediction(client, seeded_prediction):
    resp = client.get("/history")
    assert resp.status_code == 200
    assert "Smart Aid" in resp.text
    assert "seeded.devpost.com" in resp.text


def test_history_pagination_is_clamped(client, seeded_prediction):
    """page/limit обмежуються (захист від ?limit=100000)."""
    assert client.get("/history?page=0&limit=1").status_code == 200
    assert client.get("/history?page=99999&limit=99999").status_code == 200


def test_selector_page(client):
    assert client.get("/selector").status_code == 200


# ── Видалення ───────────────────────────────────────────────────────────


def test_delete_single_history_item(client, seeded_prediction):
    resp = client.delete(f"/history/{seeded_prediction}")
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"

    assert client.get(f"/ideas/{seeded_prediction}").status_code == 404


def test_delete_all_history(client, seeded_prediction):
    resp = client.delete("/history/all")
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"

    from config.settings import SETTINGS
    from src.db import DuckDBPool, get_connection

    con = get_connection(read_only=True)
    try:
        row = con.execute("SELECT COUNT(*) FROM predictions").fetchone()
        # Діагностика замість тихого `None[0]` (етап 21): цей тест іноді падає
        # в ПОВНОМУ прогоні (спостережено 1 раз за 7) і завжди проходить
        # окремо. Належить до відомого класу флаків «гонка фонового потоку
        # аудиту з межами фікстур DuckDBPool» (етапи 15/16, та сама історія,
        # що в `test_record_ai_call_writes_row`). Наступного разу одразу видно,
        # яке з'єднання і на яку базу воно вказує.
        assert row is not None and row[0] == 0, (
            f"fetchone() -> {row!r}; db_path={SETTINGS.db_path}; "
            f"pool: read_con={DuckDBPool._read_con is not None}, "
            f"write_con={DuckDBPool._write_con is not None}; "
            f"з'єднання {type(con).__name__} -> {type(getattr(con, 'con', None)).__name__}, "
            f"read_only={getattr(con, 'read_only', None)}"
        )
    finally:
        con.close()


# ── Зворотний зв'язок ───────────────────────────────────────────────────


@patch("src.analyzer.evolution_engine.trigger_auto_evolution_check")
def test_feedback_writes_row(mock_evolution, client, seeded_prediction):
    resp = client.post(
        f"/feedback/{seeded_prediction}", data={"won": "true", "actual_place": "1"}
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"

    from src.db import get_connection

    con = get_connection(read_only=True)
    try:
        row = con.execute(
            "SELECT won, actual_place FROM feedback WHERE prediction_id = ?", [PRED_ID]
        ).fetchone()
    finally:
        con.close()
    assert row is not None
    assert row[1] == 1


@patch("src.analyzer.evolution_engine.trigger_auto_evolution_check")
def test_feedback_unknown_prediction_is_404(mock_evolution, client):
    resp = client.post("/feedback/nope", data={"won": "false"})
    assert resp.status_code == 404


# ── Генерація ТЗ і активів ──────────────────────────────────────────────


@patch("src.analyzer.techspec_pipeline.generate_and_save_techspec")
def test_generate_techspec_uses_pipeline(mock_gen, client, seeded_prediction):
    mock_gen.return_value = {"status": "ok", "hours": 48}
    resp = client.post(f"/techspec/{seeded_prediction}/0")
    assert resp.status_code == 200
    assert resp.json()["hours"] == 48
    mock_gen.assert_called_once()


@patch("src.analyzer.assets_generator.generate_project_assets")
def test_generate_assets_requires_techspec(mock_assets, client, seeded_prediction):
    mock_assets.return_value = {"readme": "# hi"}
    resp = client.post(f"/generate_assets/{seeded_prediction}")
    assert resp.status_code == 200
    assert resp.json()["readme"] == "# hi"


def test_generate_assets_unknown_is_404(client):
    resp = client.post("/generate_assets/nope")
    assert resp.status_code == 404


# ── ML-стан ─────────────────────────────────────────────────────────────


def test_retrain_check_returns_json(client):
    resp = client.get("/ml/retrain-check")
    assert resp.status_code == 200
    body = resp.json()
    assert "suggest_retrain" in body


def test_feedback_triggers_retrain_readiness(client):
    """Приймання етапа 36: штучний запис у `feedback` запускає
    «є готовність до перенавчання» у `/ml/retrain-check`.

    **Чому це важливо:** до етапа 36 `feedback` НЕ враховувався взагалі —
    система реагувала лише на нові хакатони. Тобто вона могла накопичити
    десятки «програв/виграв» і не перенавчитись: не вчилась з реальних
    результатів, а з моків.

    Тест ізолює саме feedback-тригер: `has_model=True` (фікстура
    `mock_ml_model`), тож тригер «моделі немає» не маскує результат.
    """
    import duckdb

    from src.db import get_connection
    from src.ml.retrain_policy import FEEDBACK_THRESHOLD

    # Прибираємо мітку останнього тренування: вона може лишитись від
    # іншого тесту (`test_data_dir` СЕСІЙНИЙ), і тоді фільтр
    # `created_at > last` відкинув би наші свіжі факти — тест став би
    # залежним від порядку виконання.
    from config.settings import SETTINGS
    from pathlib import Path as _P

    _P(SETTINGS.models_dir, "last_train_time.txt").unlink(missing_ok=True)

    # Досить фактів, щоб перебити поріг
    con = get_connection(read_only=False)
    for i in range(FEEDBACK_THRESHOLD):
        pid = f"fb_trigger_{i}"
        con.execute(
            """INSERT INTO predictions (id, hackathon_url, generated_at,
                   idea_1_title, idea_1_description, idea_1_score,
                   idea_2_title, idea_2_description, idea_2_score,
                   idea_3_title, idea_3_description, idea_3_score,
                   selected_idea, techspec)
               VALUES (?, 'http://x.devpost.com/', current_timestamp,
                       'a','b',0.5,'c','d',0.5,'e','f',0.5,1,NULL)""",
            [pid],
        )
        con.execute(
            "INSERT INTO feedback VALUES (?, TRUE, 1, current_timestamp)",
            [pid],
        )
    con.commit()
    con.close()

    resp = client.get("/ml/retrain-check")
    assert resp.status_code == 200
    body = resp.json()

    readiness = body["readiness"]
    assert readiness["ready"] is True, (
        f"feedback-тригер не спрацював: {readiness}"
    )
    assert any("фактів feedback" in r for r in readiness["reasons"]), (
        f"серед причин немає feedback: {readiness['reasons']}"
    )
    assert readiness["facts"]["new_feedback"] >= FEEDBACK_THRESHOLD
    # Готове речення для UI — не JSON
    assert "готовність" in body["readiness_text"]


def test_retrain_check_reports_drift_with_action(client):
    """Приймання етапа 36: PSI-поріг тригерить СТАН (сповіщення + пропозиція).

    До етапа `detect_drift()` лише логував `logger.info` і повертав bool —
    це не дія: ніхто не бачив сповіщення. Тепер маршрут віддає готовий
    текст сповіщення і готову пропозицію перенавчання.
    """
    resp = client.get("/ml/retrain-check")
    assert resp.status_code == 200
    drift = resp.json()["drift"]

    for key in ("drifted", "checked", "psi", "psi_threshold",
                "notification", "proposal"):
        assert key in drift, f"відповідь не містить {key}"

    if drift["checked"] and drift["drifted"]:
        # Дія: число + сповіщення + конкретний крок
        assert drift["psi"] is not None
        assert drift["psi"] > drift["psi_threshold"]
        assert "PSI" in drift["notification"]
        assert "перенавчити" in drift["proposal"]
    else:
        # Чесна невизначеність, а не «дрейфу немає» навіть коли не перевірили
        assert drift["notification"] is None


def test_retrain_check_cooldown_suppresses_button_but_not_facts(client):
    """Кулдаун ховає КНОПКУ, а не факти.

    Якщо кулдаун приховував би й `readiness`, користувач не зрозумів би,
    ЧОМУ кнопка недоступна, — і це була б ще одна форма неправди в UI.
    """
    from config.settings import SETTINGS
    from pathlib import Path as _P

    # Робимо так, ніби тренування було щойно
    cooldown = _P(SETTINGS.models_dir) / "last_train_time.txt"
    cooldown.parent.mkdir(parents=True, exist_ok=True)
    import time as _t

    cooldown.write_text(str(_t.time()), encoding="utf-8")

    resp = client.get("/ml/retrain-check")
    body = resp.json()

    assert body["cooldown_active"] is True
    assert body["suggest_retrain"] is False, "кулдаун має ховати кнопку"
    # АЛЕ факти лишаються чесними
    assert "readiness" in body and "readiness_text" in body
    assert isinstance(body["readiness"]["ready"], bool)

    cooldown.unlink(missing_ok=True)


@patch("src.api.routes_ml.run_ml_pipeline")
def test_retrain_starts_background_task(mock_pipeline, client):
    resp = client.post("/ml/retrain")
    assert resp.status_code == 200
    assert resp.json()["status"] == "retraining started"


@patch("src.api.routes_ml.run_ml_pipeline")
def test_retrain_returns_report(mock_pipeline, client):
    """Етап 35, крок ③: POST повертає звіт «чемпіон/чемпіон збережений/відкат».

    Навчання йде у фоні, тому `report` — останній ЗАВЕРШЕНИЙ звіт (чесно
    підписаний `report_note`), а не вигаданий результат поточного запуску.
    """
    resp = client.post("/ml/retrain")
    assert resp.status_code == 200
    body = resp.json()

    assert "report" in body, "POST має повертати звіт"
    assert "report_url" in body, "має бути шлях до поточного звіту"
    assert body["report_url"] == "/ml/retrain-report"
    # Звіт має чесний outcome — або реальне рішення, або чесна відсутність
    assert body["report"]["outcome"] in (
        "champion", "champion_kept", "rollback", "no_data", "error"
    ), body["report"]
    assert body["report"].get("label")


def test_retrain_report_endpoint(client):
    """GET /ml/retrain-report віддає те саме джерело, що й POST."""
    resp = client.get("/ml/retrain-report")
    assert resp.status_code == 200
    report = resp.json()["report"]
    assert report["outcome"] in (
        "champion", "champion_kept", "rollback", "no_data", "error"
    )
    assert report.get("label")


@patch("src.api.routes_ml.run_ml_pipeline")
def test_retrain_report_is_not_faked(mock_pipeline, client):
    """Звіт не може вигадувати «чемпіон» до того, як гейт вирішив.

    У CI `data/` немає -> нічого не вирішувалось -> `no_data`. Якщо
    ендпоінт повертав би `champion` за замовчуванням, цей тест це зловив би.
    """
    from config.settings import SETTINGS
    from pathlib import Path as _P

    if not (_P(SETTINGS.models_dir) / "metrics_history.jsonl").exists():
        resp = client.get("/ml/retrain-report")
        assert resp.json()["report"]["outcome"] == "no_data", (
            "без даних звіт має бути чесним `no_data`, а не вигаданим станом"
        )


def test_evolution_endpoint_returns_json(client):
    resp = client.get("/ml/evolution")
    assert resp.status_code == 200
    assert isinstance(resp.json(), (dict, list))


def test_recommend_endpoint_does_not_crash(client):
    """Рекомендація: 200 або чесний 404 (нема чого рекомендувати)."""
    resp = client.get("/api/hackathon/recommend")
    assert resp.status_code in (200, 404)
    if resp.status_code == 404:
        assert "error" in resp.json()
