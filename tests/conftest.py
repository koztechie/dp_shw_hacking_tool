import pytest
import tempfile
import shutil
import time
from pathlib import Path
import duckdb
import pickle
import os
from unittest.mock import patch

@pytest.fixture(scope="session")
def test_data_dir():
    """АНТИКРИХКІСТЬ: Тимчасова директорія для тестових даних."""
    temp_dir = Path(tempfile.mkdtemp(prefix="dp_shw_test_"))
    yield temp_dir
    # Cleanup після всіх тестів
    if temp_dir.exists():
        shutil.rmtree(temp_dir)

@pytest.fixture(scope="session")
def test_db(test_data_dir):
    """АНТИКРИХКІСТЬ: Ізольована тестова БД зі СХЕМОЮ, ІДЕНТИЧНОЮ продакшен-ській.

    Етап 19 PLAN_64: раніше тут були РУЧНІ CREATE, які розійшлися з
    `src/db.py` (у тестовій таблиці hackathons не було participant_count →
    міграція v4 падала з BinderException). Тепер єдине джерело правди
    схеми — MIGRATIONS; `schema_version` створюємо окремо, бо він живе
    поза списком міграцій (див. init_db).
    """
    db_path = test_data_dir / "test.duckdb"
    con = duckdb.connect(str(db_path))

    from src.db import MIGRATIONS

    con.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)")
    for migration in MIGRATIONS:
        con.execute(migration)

    con.close()
    return db_path

@pytest.fixture
def db_connection(test_db):
    """АНТИКРИХКІСТЬ: Тимчасове з'єднання з БД для кожного тесту."""
    con = duckdb.connect(str(test_db))
    yield con
    con.close()

@pytest.fixture
def sample_hackathon(db_connection):
    """Тестовий хакатон."""
    hackathon_id = "test_hackathon_001"
    db_connection.execute("""
        INSERT INTO hackathons (id, title, url, start_date, end_date, prize_total)
        VALUES (?, ?, ?, ?, ?, ?)
    """, [
        hackathon_id,
        "Test Hackathon 2024",
        "https://devpost.com/test-hackathon",
        "2024-01-01 00:00:00",
        "2024-01-15 23:59:59",
        "$10,000"
    ])
    return hackathon_id

@pytest.fixture
def sample_project(db_connection, sample_hackathon):
    """Тестовий проект.

    `award_type` задано явно (етап 20): фікстури мають дотримуватися контракту
    «100% міток мають award_type», інакше аудит на тестовій базі хибно спрацює.
    """
    project_id = "test_project_001"
    db_connection.execute("""
        INSERT INTO projects (id, hackathon_id, title, description, is_winner, likes, award_type)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, [
        project_id,
        sample_hackathon,
        "Test Project",
        "This is a test project description for unit testing.",
        False,
        42,
        "none"
    ])
    return project_id

@pytest.fixture
def sample_features(db_connection, sample_project):
    """Тестові features."""
    db_connection.execute("""
        INSERT INTO features (project_id, description_length, tech_count, uses_sponsor_tech, has_video_demo, has_github)
        VALUES (?, ?, ?, ?, ?, ?)
    """, [
        sample_project,
        500,
        5,
        True,
        True,
        True
    ])
    return sample_project

@pytest.fixture
def mock_ml_model(test_data_dir):
    """АНТИКРИХКІСТЬ: Мок ML моделі для тестів."""
    from sklearn.ensemble import RandomForestClassifier
    import numpy as np
    
    # Створюємо просту модель
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    X = np.random.rand(100, 5)
    y = np.random.randint(0, 2, 100)
    model.fit(X, y)
    
    # Зберігаємо в тестову директорію (шлях 'data/models' для сумісності з health check)
    models_dir = test_data_dir / "data" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = models_dir / "best_model.pkl"
    features_path = models_dir / "feature_names.pkl"
    
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    
    with open(features_path, "wb") as f:
        pickle.dump(["feat1", "feat2", "feat3", "feat4", "feat5"], f)

    # Етап 27: артефакти мають бути підписані, інакше перевірка HMAC
    # (спільна для гейту, /health і прогнозу) вважатиме їх підміненими,
    # і /health почне віддавати 503 там, де тест чекає 200. Тобто фікстура
    # має представляти САМЕ валідну модель, а не «щось, що схоже на модель».
    import hashlib
    import hmac

    # Той самий ключ, що й верифікація (artifact_guard) — інакше фікстура
    # підписувала б «своїм» ключем, а перевірка шукала б інший, і /health
    # віддавав би 503 на цілком валідній моделі.
    from src.ml.artifact_guard import get_signing_key

    secret = get_signing_key()
    for artifact in (model_path, features_path):
        artifact.with_suffix(".sig").write_bytes(
            hmac.new(secret, artifact.read_bytes(), hashlib.sha256).digest()
        )

    return model_path, features_path

@pytest.fixture
def mock_api_response():
    """АНТИКРИХКІСТЬ: Мок відповіді від AI API."""
    return {
        "ideas": [
            {
                "title": "Test Idea",
                "tagline": "A test idea for unit testing",
                "problem": "Test problem",
                "solution": "Test solution",
                "tech_stack": ["Python", "FastAPI"],
                "why_wins": "Because it's a test"
            }
        ]
    }

@pytest.fixture(autouse=True)
def mock_environment():
    """АНТИКРИХКІСТЬ: Мок змінних оточення для всіх тестів."""
    with patch.dict(os.environ, {
        "MIMO_API_KEY": "test_key_12345",
        "OPENROUTER_API_KEY": "test_or_key_12345",
        "SENTRY_DSN": "",
        "ENV": "testing"
    }):
        yield

@pytest.fixture(autouse=True)
def patch_db_settings(test_db):
    """АНТИКРИХКІСТЬ: Забезпечує, щоб усі тести використовували тестову БД та очищає пул з'єднань."""
    from config.settings import SETTINGS
    from src.db import DuckDBPool
    
    DuckDBPool.shutdown()
    
    original_path = SETTINGS.db_path
    SETTINGS.db_path = test_db
    
    yield

    # Етап 10 PLAN_64: дренуємо чергу аудиту в ТЕСТОВУ БД, поки db_path ще
    # перенаправлений. Інакше фоновий воркер (кожні 5 с) встигає записати
    # тестові запити в РЕАЛЬНУ audit_log у момент між тестами — перевірено:
    # до цього фіксувалось 11 сторонніх рядків у data/dp_shw.duckdb.
    try:
        from src.api.middleware import _audit_queue, _audit_flush_event

        if _audit_queue:
            _audit_flush_event.set()
            for _ in range(40):  # максимум ~2 с, зазвичай 0
                if not _audit_queue:
                    break
                time.sleep(0.05)
    except Exception:
        pass

    DuckDBPool.shutdown()
    SETTINGS.db_path = original_path


@pytest.fixture(autouse=True)
def redirect_models_dir(test_data_dir):
    """Етап 10 PLAN_64: тести НЕ пишуть у реальний `data/models`.

    Усі артефакти моделей (best_model.pkl, ensemble.pkl, feature_names.pkl,
    metrics_history.jsonl, last_train_*.txt, registry/) проходять через
    `SETTINGS.models_dir` — тепер це єдине джерело правди, і воно
    перенаправляється в тестову директорію.

    Гард: після повного прогону `find data -type f -newer <знімок>` має бути
    порожнім (перевіряється етапом 10 PLAN_64).
    """
    from config.settings import SETTINGS

    original = SETTINGS.models_dir
    target = test_data_dir / "data" / "models"
    target.mkdir(parents=True, exist_ok=True)
    SETTINGS.models_dir = target
    yield
    SETTINGS.models_dir = original


@pytest.fixture(autouse=True)
def redirect_cache_dir(test_data_dir, monkeypatch):
    """Етап 12 PLAN_64: кеш і лічильник запитів не пишуть у виробничий `data/cache`.

    Модулі тримають шляхи в константах на рівні модуля (`CACHE_PATH`,
    `RATE_FILE`, `TRENDS_FILE`), тому одного патчу SETTINGS недостатньо —
    константи теж перенаправляються. Раніше прогін тестів оновлював
    `data/cache/rate_limit.json` і `smart_hackathon_selector_cache.json`.
    """
    import importlib

    from config.settings import SETTINGS

    target = test_data_dir / "data" / "cache"
    target.mkdir(parents=True, exist_ok=True)

    original = SETTINGS.cache_dir
    SETTINGS.cache_dir = target

    cache_mod = importlib.import_module("src.analyzer.cache")
    monkeypatch.setattr(cache_mod, "CACHE_PATH", target, raising=False)
    monkeypatch.setattr(
        importlib.import_module("src.analyzer.rate_limiter"),
        "RATE_FILE",
        target / "rate_limit.json",
        raising=False,
    )
    monkeypatch.setattr(
        importlib.import_module("src.scraper.trend_scraper"),
        "TRENDS_FILE",
        target / "global_trends.json",
        raising=False,
    )

    yield

    SETTINGS.cache_dir = original
