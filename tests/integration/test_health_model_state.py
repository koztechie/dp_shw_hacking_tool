"""Стани `/health` щодо моделі (етап 28 PLAN_64).

Приймання етапа:

  * з dummy-моделлю `/health` -> 503 **або** `untrained`;
  * з реальною -> `ok`;
  * тест на обидва стани.

Крім них перевіряємо два стани, які випливають із дизайну:

  * `untrained` — моделі немає (плановий стан до етапа 31) -> 200;
  * `degraded`  — «стара модель»: працює, але ознаки не збігаються з
                  `ML_FEATURES` -> 200 + загальний статус `degraded`.

Головний принцип (антикрихкість етапа): **неправдивий health-check гірший
за його відсутність**. Раніше `/health` міг сказати `ok`, бо дивився лише
на наявність валідного файлу — а модель може вантажитись і падати на
прогнозі. Тепер три шари: файли -> фактичний `predict` -> звірка ознак.

Увага на ізоляцію: `test_data_dir` СЕСІЙНИЙ, а `mock_ml_model` не прибирає
за собою — тож файли моделі переживають між тестами. Кожен тест тут сам
керує станом каталогу, інакше результат залежав би від порядку тестів.
"""
import hashlib
import hmac
import pickle

import numpy as np
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

from config.features import ML_FEATURES


@pytest.fixture
def models_dir(test_data_dir):
    """Каталог моделей, ПОЧИЩЕНИЙ перед кожним тестом цього модуля."""
    d = test_data_dir / "data" / "models"
    d.mkdir(parents=True, exist_ok=True)
    for f in d.iterdir():
        if f.is_file():
            f.unlink()
    return d


@pytest.fixture
def health_client(test_db, models_dir, test_data_dir):
    """TestClient для `/health`. Стан моделі задає сам тест через `models_dir`."""
    with patch.dict("os.environ", {"API_SECRET_KEY": "test_api_key"}):
        from src.api.main import app, limiter

        with patch("src.api.main.DB_PATH", test_db), \
             patch("src.api.main.PROJECT_ROOT", test_data_dir):
            limiter.reset()
            client = TestClient(app)
            client.headers.update({
                "X-API-Key": "test_api_key",
                "Origin": "http://localhost:8000",
            })
            yield client


def _sign(path):
    """Підписує артефакт ТИМ САМИМ ключем, що й верифікація."""
    from src.ml.artifact_guard import get_signing_key

    path.with_suffix(".sig").write_bytes(
        hmac.new(get_signing_key(), path.read_bytes(),
                 hashlib.sha256).digest()
    )


def _write_model(models_dir, feature_names):
    """Створює ПІДПИСАНУ модель, навчену на `len(feature_names)` ознаках.

    Кількість ознак у навчанні ЗБИГАЄТЬСЯ з `feature_names` — інакше
    `predict_proba` впаде на «X has N features» раніше, ніж ми встигаємо
    перевірити звірку ознак, і тест ловитиме не те.
    """
    from sklearn.ensemble import RandomForestClassifier

    n = len(feature_names)
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(np.random.rand(100, n), np.random.randint(0, 2, 100))

    model_path = models_dir / "best_model.pkl"
    names_path = models_dir / "feature_names.pkl"
    model_path.write_bytes(pickle.dumps(model))
    names_path.write_bytes(pickle.dumps(list(feature_names)))
    _sign(model_path)
    _sign(names_path)
    return model_path, names_path


# ── Приймання: обидва стани ──────────────────────────────────────────────


def test_health_dummy_model_is_not_ok(health_client, models_dir):
    """Приймання: з dummy-моделлю `/health` НЕ каже `ok`.

    Dummy = 0-байтний файл (те, що й лежало в `data/models` до етапа 27).
    Він не проходить шар 1 (розмір/підпис/завантаження) -> `error` -> 503.

    Приймання приймає і 503, і `untrained` — ми даємо 503, бо артефакт Є,
    але він битий: це саме той випадок, коли ховати проблему за 200
    означало б брехати моніторингу.
    """
    (models_dir / "best_model.pkl").write_bytes(b"")
    (models_dir / "feature_names.pkl").write_bytes(b"")

    response = health_client.get("/health")
    data = response.json()

    assert response.status_code == 503
    assert data["components"]["ml_model"]["status"] == "error"
    assert data["is_trained"] is False
    assert "critical" in data["status"]
    assert "ml_model" in data.get("critical_failures", [])


def test_health_real_model_is_ok(health_client, models_dir):
    """Приймання: з реальною моделлю `/health` каже `ok`.

    «Реальна» = підписана + вантажиться + прогнозує + її `feature_names`
    ЗБИГАЄТЬСЯ з `ML_FEATURES`. Усі три шари проходять.
    """
    _write_model(models_dir, list(ML_FEATURES))

    response = health_client.get("/health")
    data = response.json()

    assert response.status_code == 200
    ml = data["components"]["ml_model"]
    assert ml["status"] == "ok"
    assert data["is_trained"] is True
    assert ml["details"]["features_matched"] is True
    # Шар 2: факт прогону мікро-тензора, а не лише «файл є»
    assert 0.0 <= ml["details"]["micro_probability"] <= 1.0
    assert ml["details"]["n_features"] == len(ML_FEATURES)


# ── Інші стани з дизайну ─────────────────────────────────────────────────


def test_health_without_model_is_untrained_not_503(health_client, models_dir):
    """Моделі немає -> `untrained`, 200, `is_trained=false`.

    Не 503: відсутність моделі — ПЛАНОВИЙ стан до етапа 31, а ховати його
    за 503 означало б хибне «здоров'я» (саме так F10 видавав 503).
    """
    response = health_client.get("/health")
    data = response.json()

    assert response.status_code == 200
    ml = data["components"]["ml_model"]
    assert ml["status"] == "untrained"
    assert data["is_trained"] is False
    assert data["status"] == "ok"
    assert "ml_model" not in data.get("critical_failures", [])


def test_health_stale_model_is_degraded(health_client, models_dir):
    """«Стара модель» (інші ознаки) -> `degraded`, 200, `is_trained=true`.

    Модель ПРАЦЮЄ (прогнозує на своїх ознаках), але її `feature_names`
    не збігаються з `ML_FEATURES` — вона навчена на старому наборі.

    203 рядки тут хитрі: це НЕ 503 (сервіс відповідає, прогнози ідуть),
    але й НЕ `ok` — моніторинг має бачити розбіжність через
    `degraded_components`.
    """
    stale = ["feat1", "feat2", "feat3", "feat4", "feat5"]
    _write_model(models_dir, stale)

    response = health_client.get("/health")
    data = response.json()

    assert response.status_code == 200
    ml = data["components"]["ml_model"]
    assert ml["status"] == "degraded"
    # Стара модель — це все ще навчена модель
    assert data["is_trained"] is True
    assert data["status"] == "degraded"
    assert data["degraded_components"] == ["ml_model"]
    assert ml["details"]["features_matched"] is False
    assert ml["details"]["missing_features"] == sorted(
        set(ML_FEATURES) - set(stale)
    )
    # Не критично: не має впасти в critical_failures
    assert "ml_model" not in data.get("critical_failures", [])


def test_health_unloadable_model_is_error(health_client, models_dir):
    """Підписана, але зіпсована після підпису модель -> 503.

    Стресор «тест залив прод»: файл існує, розмір нормальний, підпис Є —
    але вміст підмінений. Шар 1 (HMAC) має це зловити до прогнозу.
    """
    _write_model(models_dir, list(ML_FEATURES))
    # Підміна ПІСЛЯ підпису: підпис тепер не збігається з вмістом
    (models_dir / "best_model.pkl").write_bytes(pickle.dumps({"dummy": 1}))

    response = health_client.get("/health")
    data = response.json()

    assert response.status_code == 503
    assert data["components"]["ml_model"]["status"] == "error"
    assert data["is_trained"] is False


def test_health_model_that_cannot_predict_is_error(health_client, models_dir):
    """Модель вантажиться, але НЕ вміє прогнозувати -> 503.

    Це головний крок етапа 28: раніше така модель отримала б `ok`, бо
    `/health` перевіряв лише `isinstance(model, dict)`. Тепер шар 2 робить
    ФАКТИЧНИЙ `predict_proba` на мікро-тензорі.

    Тут модель навчена на 5 ознаках, а `feature_names.pkl` каже 19 —
    `predict_proba` падає на розбіжності кількості колонок.
    """
    from sklearn.ensemble import RandomForestClassifier

    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(np.random.rand(100, 5), np.random.randint(0, 2, 100))

    model_path = models_dir / "best_model.pkl"
    names_path = models_dir / "feature_names.pkl"
    model_path.write_bytes(pickle.dumps(model))
    names_path.write_bytes(pickle.dumps(list(ML_FEATURES)))  # 19, а не 5
    _sign(model_path)
    _sign(names_path)

    response = health_client.get("/health")
    data = response.json()

    assert response.status_code == 503
    ml = data["components"]["ml_model"]
    assert ml["status"] == "error"
    assert data["is_trained"] is False
    assert any("predict-проба" in p for p in ml["details"]["problems"])


def test_health_is_trained_is_boolean_everywhere(health_client, models_dir):
    """`is_trained` — булеве поле верхнього рівня (етап 50 читатиме його).

    UI показує «Модель не навчена» саме за `is_trained=false`, тому поле
    має існувати завжди і бути саме булевим (не рядком, не `None`).
    """
    response = health_client.get("/health")
    data = response.json()

    assert isinstance(data["is_trained"], bool)
    # Порожній каталог -> моделі немає
    assert data["is_trained"] is False
