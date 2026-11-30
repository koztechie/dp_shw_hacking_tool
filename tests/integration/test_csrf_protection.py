"""Захист CSRF: «усі мутації захищені і працюють» (етап 7 PLAN_64).

Два напрямки для КОЖНОГО мутативного маршруту:
  1) без X-CSRF-Token  -> 403 з текстом «CSRF» (захист працює);
  2) з валідним токеном -> НЕ такий 403 (захист не ламає роботу).

Тести працюють у режимі ENV=production (у conftest ENV=testing, і middleware
його цілком пропускає — тому тут явно перемикаємо, інакше ми б перевіряли
нічого). Важкі листи (скрапер, навчання, ШІ) замокані: тест не ходить у мережу.
"""
import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from config.settings import SETTINGS
from src.api.middleware import _generate_csrf_token, _verify_csrf_token

# (метод, шлях, kwargs для client.<method>)
MUTATIONS = [
    ("post", "/analyze/url", {"data": {"url": "https://devpost.com/x"}}),
    ("post", "/analyze/html", {"files": {"file": ("t.html", b"<html></html>", "text/html")}}),
    ("post", "/training/start", {"data": {"pages": "1"}}),
    ("post", "/training/reset", {}),
    ("post", "/onboarding/complete", {}),
    ("post", "/cache/clear", {}),
    ("post", "/techspec/nonexistent/0", {}),
    ("post", "/ml/retrain", {}),
    ("post", "/feedback/nonexistent", {}),
    ("post", "/generate_assets/nonexistent", {}),
    ("delete", "/history/all", {}),
    ("delete", "/history/nonexistent", {}),
]


@pytest.fixture(autouse=True)
def heavy_leaves_patched(monkeypatch):
    """Важкі листи -> ніякої мережі/навчання під час тесту."""
    monkeypatch.setattr(
        "src.analyzer.pipeline.analyze_hackathon",
        lambda url: {"prediction_id": "csrf-test"},
        raising=False,
    )
    monkeypatch.setattr(
        "src.analyzer.pipeline.analyze_hackathon_offline",
        lambda html: {"prediction_id": "csrf-test"},
        raising=False,
    )
    monkeypatch.setattr(
        "src.analyzer.techspec_pipeline.generate_and_save_techspec",
        lambda *a, **k: {"status": "ok"},
        raising=False,
    )
    monkeypatch.setattr(
        "src.analyzer.assets_generator.generate_project_assets",
        lambda *a, **k: {"status": "ok"},
        raising=False,
    )
    monkeypatch.setattr(
        "src.scraper.orchestrator.run_full_ingestion",
        lambda *a, **k: None,
        raising=False,
    )
    monkeypatch.setattr("src.api.routes_ml.run_ml_pipeline", lambda: None, raising=False)


@pytest.fixture
def prod_client(test_db, mock_ml_model, test_data_dir):
    """Клієнт, що виглядає як браузер з localhost (127.0.0.1) у режимі prod."""
    with patch.dict(os.environ, {"ENV": "production"}):
        from src.api.main import app, limiter

        with patch("src.api.main.DB_PATH", test_db), patch(
            "src.api.main.PROJECT_ROOT", test_data_dir
        ):
            limiter.reset()
            client = TestClient(app, client=("127.0.0.1", 8000))
            client.headers.update(
                {
                    "X-API-Key": SETTINGS.api_secret_key,
                    "Origin": "http://127.0.0.1:8000",
                }
            )
            yield client
            limiter.reset()


def _csrf_token_from_server(client) -> str:
    """Беремо токен саме з ендпоінта — так тестується узгодженість
    GET /api/csrf-token ↔ middleware (саме ця узгодженість і ламалась)."""
    resp = client.get("/api/csrf-token")
    assert resp.status_code == 200, resp.text
    token = resp.json().get("csrf_token")
    assert token, f"порожній токен: {resp.text}"
    return token


def test_csrf_token_endpoint_works(prod_client):
    """④ Гард від регресії 'NoneType is not callable' на /api/csrf-token."""
    resp = prod_client.get("/api/csrf-token")
    assert resp.status_code == 200
    body = resp.json()
    assert body["csrf_token"]
    assert body["header"] == "X-CSRF-Token"


@pytest.mark.parametrize("method,path,kwargs", MUTATIONS, ids=[m[1] for m in MUTATIONS])
def test_mutation_without_token_is_blocked(prod_client, method, path, kwargs):
    """Кожен POST/DELETE без токена -> 403 «CSRF» (захист є)."""
    resp = getattr(prod_client, method)(path, **kwargs)
    assert resp.status_code == 403, f"{method.upper()} {path}: {resp.status_code} {resp.text[:200]}"
    assert "CSRF" in resp.text, f"403 не від CSRF: {resp.text[:200]}"


@pytest.mark.parametrize("method,path,kwargs", MUTATIONS, ids=[m[1] for m in MUTATIONS])
def test_mutation_with_token_works(prod_client, method, path, kwargs):
    """Кожен POST/DELETE з валідним токеном -> проходить CSRF (не 403-CSRF).

    Очікуваний результат самого маршруту може бути будь-яким (200/400/404/422/
    409/429) — важливо, що це НЕ відмова CSRF: захист не ламає роботу.
    """
    token = _csrf_token_from_server(prod_client)
    resp = getattr(prod_client, method)(path, headers={"X-CSRF-Token": token}, **kwargs)
    assert not (
        resp.status_code == 403 and "CSRF" in resp.text
    ), f"{method.upper()} {path} заблоковано CSRF навіть з токеном: {resp.text[:200]}"


def test_mutation_with_wrong_token_is_blocked(prod_client):
    """Хибний токен -> 403 (неможливо підробити випадковим значенням)."""
    resp = prod_client.post("/cache/clear", headers={"X-CSRF-Token": "deadbeef" * 8})
    assert resp.status_code == 403
    assert "CSRF" in resp.text


def test_mutation_with_bad_origin_is_blocked(prod_client):
    """Другий шар: підозрільне походження -> 403 навіть з валідним токеном."""
    token = _csrf_token_from_server(prod_client)
    resp = prod_client.post(
        "/cache/clear",
        headers={"X-CSRF-Token": token, "Origin": "http://evil.example"},
    )
    assert resp.status_code == 403
    assert "Origin" in resp.text


def test_token_window_and_mismatch():
    """Токен чинний у поточному й попередньому вікні, чужий — ні."""
    secret = SETTINGS.csrf_secret or "test-secret"
    token = _generate_csrf_token(secret)
    assert _verify_csrf_token(token, secret)
    assert not _verify_csrf_token(token, "other-secret")
    assert not _verify_csrf_token("", secret)
    assert not _verify_csrf_token(None, secret)


def test_testing_env_still_bypasses(test_db, mock_ml_model, test_data_dir):
    """У тестовому режимі CSRF не чинний (autouse-фікстура ставить ENV=testing):
    це свідомий компроміс, а не діра — реальний захист перевіряють тести вище,
    які вмикають ENV=production."""
    assert os.getenv("ENV") == "testing"
    with patch("src.api.main.DB_PATH", test_db):
        from src.api.main import app

        client = TestClient(app)
        resp = client.post("/cache/clear")
        assert "CSRF" not in resp.text
