"""Лічильник цілі в `/training/status` (етап 25 PLAN_64).

Приймання: **є число-ціль і поточне значення**. Тобто ендпоінт має віддати
одночасно «скільки зібрано» і «до якої цілі», а не лише кількість хакатонів
(як раніше — тоді «зібрано X, потрібно ще ~Y» доводилося рахувати в голові).
"""
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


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


def test_training_status_reports_target_and_current(client):
    from config.data_target import TARGET_PROJECTS

    resp = client.get("/training/status")
    assert resp.status_code == 200
    data = resp.json()

    # Сумісність з UI (training.html) — ці ключі видаляти не можна
    assert "hackathons_collected" in data
    assert "is_running" in data

    # Лічильник цілі (етап 25)
    assert data["target_projects"] == TARGET_PROJECTS
    assert isinstance(data["projects_collected"], int)
    assert data["projects_remaining"] == max(0, TARGET_PROJECTS - data["projects_collected"])
    assert data["target_reached"] == (data["projects_collected"] >= TARGET_PROJECTS)
    assert isinstance(data["positives"], int)
    assert data["message"], "повідомлення має містити «зібрано / потрібно ще»"
    assert str(TARGET_PROJECTS) in data["message"]


def test_training_status_message_matches_the_numbers(client):
    """Повідомлення не має розходитись із числами в тілі відповіді."""
    from config.data_target import TARGET_PROJECTS

    data = client.get("/training/status").json()
    projects = data["projects_collected"]
    if projects is None:
        pytest.skip("БД недоступна в цьому прогоні — значення невідомі")
    assert f"зібрано {projects}" in data["message"]
    assert str(max(0, TARGET_PROJECTS - projects)) in data["message"]


def test_training_page_renders_with_stage36_elements(client):
    """Сторінка тренування рендериться з елементами етапа 36.

    **Чому окремий тест:** я помилково лишив незакритий `<div>` при
    додаванні секції дрейфу — Jinja віддав би 200 і з битою розміткою,
    і UI зламався б непомітно для тестів, які перевіряють лише код
    відповіді.
    """
    resp = client.get("/training")
    assert resp.status_code == 200
    html = resp.text

    # ① Причина готовності (не загальна фраза «рекомендуємо»)
    assert 'id="retrain-reason"' in html
    # ② Секція дрейфу зі сповіщенням і пропозицією
    assert 'id="drift-section"' in html
    assert 'id="drift-notification"' in html
    assert 'id="drift-proposal"' in html
    # JS має читати поля, які віддає /ml/retrain-check
    assert "readiness_text" in html
    assert "data.drift" in html
    # Баланс тегів: незакритий div ламає всю розмітку нижче
    assert html.count("<div") == html.count("</div>"), (
        f"незбалансовані div: {html.count('<div')} відкрито, "
        f"{html.count('</div>')} закрито"
    )
