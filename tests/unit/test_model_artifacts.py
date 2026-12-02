"""Верифікація артефактів моделі (етап 27 PLAN_64).

Приймання етапа:
  * `verify_models.py` **падає на dummy** і **проходить на реальній моделі**;
  * `predict_win_probability` **не повертає 0.0 через невалідний підпис**.

Друге — головне: раніше будь-яка помилка завантаження (відсутній ключ,
невалідний підпис, зіпсований pickle) маскувалась у `except -> return 0.0`,
і `scorer` рахував `abs(0.0 - 0.5) * 2 = 1.0` — **максимальну впевненість у
вигаданому значенні**. Зламана модель домінувала над суддівською оцінкою.
"""
import hashlib
import hmac
import pickle
import importlib.util
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.ml.artifact_guard import (
    MIN_MODEL_BYTES,
    get_signing_key,
    verify_active_artifacts,
    verify_registry,
)


def _make_model(directory: Path, name: str = "best_model.pkl",
                n_features: int = 19) -> Path:
    """Реальна (хоча й крихітна) sklearn-модель — не текстова заглушка.

    `n_features` має збігатися з `_make_feature_names`: інакше `predict`
    падає на `X has N features, but ... expecting M` раніше, ніж ми встигаємо
    перевірити саме підпис — і тест ловить не те.
    """
    from sklearn.ensemble import RandomForestClassifier

    import numpy as np

    model = RandomForestClassifier(n_estimators=5, random_state=42)
    model.fit(np.random.rand(60, n_features), np.random.randint(0, 2, 60))
    path = directory / name
    path.write_bytes(pickle.dumps(model))
    return path


def _make_feature_names(directory: Path, n: int = 19) -> Path:
    path = directory / "feature_names.pkl"
    path.write_bytes(pickle.dumps([f"f{i}" for i in range(n)]))
    return path


def _sign(path: Path, key: bytes | None = None) -> None:
    key = key if key is not None else get_signing_key()
    path.with_suffix(".sig").write_bytes(
        hmac.new(key, path.read_bytes(), hashlib.sha256).digest()
    )


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    """Тимчасовий каталог артефактів + підміна `SETTINGS.models_dir`."""
    from config.settings import SETTINGS

    d = tmp_path / "models"
    d.mkdir()
    monkeypatch.setattr(SETTINGS, "models_dir", d)
    return d


# ── Приймання: dummy падає, реальна проходить ──────────────────────────


def test_absent_is_not_an_error(models_dir):
    """Артефактів немає — плановий стан (етап 31), а НЕ дефект розгортання."""
    result = verify_active_artifacts(models_dir)
    assert result["status"] == "absent"
    assert "відсутній" in result["problems"][0]


def test_zero_byte_dummy_fails(models_dir):
    """Приймання: `verify` падає на dummy.

    Саме цей випадок і лежав у `data/models/` до етапа 27: 0-байтний
    `best_model.pkl` + `feature_names.pkl`.
    """
    (models_dir / "best_model.pkl").write_bytes(b"")
    (models_dir / "feature_names.pkl").write_bytes(b"")

    result = verify_active_artifacts(models_dir)
    assert result["status"] == "invalid"
    assert any("занадто малий" in p for p in result["problems"])
    assert any("підпис невалідний" in p for p in result["problems"])


def test_tampered_model_fails_signature(models_dir):
    """Підміна після підпису — стресор «тест залив прод»."""
    model = _make_model(models_dir)
    _make_feature_names(models_dir)
    _sign(model)
    _sign(models_dir / "feature_names.pkl")

    assert verify_active_artifacts(models_dir)["status"] == "ok"

    model.write_bytes(pickle.dumps({"dummy": "model"}))  # підміна
    result = verify_active_artifacts(models_dir)
    assert result["status"] == "invalid"
    assert any("підпис невалідний" in p for p in result["problems"])


def test_unsigned_model_fails(models_dir):
    _make_model(models_dir)
    _make_feature_names(models_dir)
    result = verify_active_artifacts(models_dir)
    assert result["status"] == "invalid"
    assert any("підпис" in p for p in result["problems"])


def test_real_model_passes(models_dir):
    """Приймання: `verify` проходить на реальній моделі."""
    model = _make_model(models_dir)
    names = _make_feature_names(models_dir)
    _sign(model)
    _sign(names)

    result = verify_active_artifacts(models_dir)
    assert result["status"] == "ok", result["problems"]
    assert result["problems"] == []
    assert result["artifacts"]["best_model.pkl"]["loadable"] is True
    assert result["artifacts"]["best_model.pkl"]["size"] > MIN_MODEL_BYTES
    # `feature_names` — непорожній список (окрема перевірка, не лише розмір)
    assert result["artifacts"]["feature_names.pkl"]["detail"] == "19 ознак"


def test_feature_names_must_be_a_non_empty_list(models_dir):
    """Розмір може бути валідним, а зміст — порожнім списком."""
    model = _make_model(models_dir)
    (models_dir / "feature_names.pkl").write_bytes(pickle.dumps([]))
    _sign(model)
    _sign(models_dir / "feature_names.pkl")

    result = verify_active_artifacts(models_dir)
    assert result["status"] == "invalid"
    assert any("непорожнім списком" in p for p in result["problems"])


def test_registry_is_reported_but_does_not_gate(models_dir):
    """Архівні моделі — інформаційно: їхня незавантажуваність не є
    дефектом РОЗГОРТАННЯ (інша версія sklearn / видалені модулі)."""
    (models_dir / "registry").mkdir()
    (models_dir / "registry" / "old_model.pkl").write_bytes(b"x" * 10)

    rows = verify_registry(models_dir)
    assert len(rows) == 1
    assert rows[0]["loadable"] is False and rows[0]["reason"]
    # і при цьому активна пара може бути відсутньою без провалу
    assert verify_active_artifacts(models_dir)["status"] == "absent"


# ── Приймання: predict не видає 0.0 через невалідний підпис ────────────


@pytest.fixture
def predictor_env(models_dir, monkeypatch):
    import src.ml.predictor as pred

    monkeypatch.setattr(pred, "MODEL_DIR", models_dir)
    monkeypatch.setattr(pred, "MODEL_PATH", models_dir / "best_model.pkl")
    monkeypatch.setattr(pred, "_model_cache", None)
    monkeypatch.setattr(pred, "_model_mtime", 0.0)
    return pred


FEATURES = {"title": "T", "uses_sponsor_tech": True, "tech_count": 5,
            "has_social_angle": True, "description_length": 500,
            "has_github": True, "readme_length": 10, "commit_count_48h": 0,
            "novelty_score": 0.5, "sponsor_challenge_match": False,
            "has_video_demo": False, "competition_density": 1.0,
            "prize_numeric": 1000, "semantic_pca_1": 0.0,
            "semantic_pca_2": 0.0, "semantic_pca_3": 0.0,
            "github_stars": 3, "github_metrics_available": True,
            "likes": 5, "team_size": 2}


def test_predict_without_model_is_neutral_not_zero(predictor_env):
    """Моделі немає -> `0.5` (чесне «не знаю»), а НЕ `0.0`.

    `0.0` = «точно програє» -> `scorer` рахує впевненість
    `abs(0.0 - 0.5) * 2 = 1.0`, тобто максимум, і зламана модель домінує
    над суддею. `0.5` дає впевненість 0.
    """
    result = predictor_env.predict_win_probability(FEATURES)
    assert isinstance(result, float)
    assert result == 0.5, f"очікував нейтральне 0.5, отримав {result}"


def test_predict_raises_on_invalid_signature_not_zero(predictor_env):
    """Приймання: **невалідний підпис НЕ перетворюється на 0.0**.

    Раніше тут стояв `except Exception -> return 0.0`, і підмінена модель
    виглядала як «точний прогноз нульової ймовірності».
    """
    models_dir = predictor_env.MODEL_DIR
    model = _make_model(models_dir)
    names = _make_feature_names(models_dir)
    _sign(model)
    _sign(names)

    # Спочатку все валідне — отримуємо РЕАЛЬНУ ймовірність
    predictor_env._model_cache = None
    predictor_env._model_mtime = 0.0
    ok = predictor_env.predict_win_probability(FEATURES)
    assert isinstance(ok, float) and 0.0 <= ok <= 1.0

    # Підміна після підпису
    model.write_bytes(pickle.dumps({"dummy": "tampered"}))
    predictor_env._model_cache = None
    predictor_env._model_mtime = 0.0

    with pytest.raises((RuntimeError, Exception)) as excinfo:
        predictor_env.predict_win_probability(FEATURES)
    assert "0.0" not in str(excinfo.value), (
        "помилка не має маскуватись під 0.0"
    )


def test_predict_garbage_probability_raises(predictor_env):
    """Модель відала щось поза [0, 1] — це зламана модель, не «поганий випадок»."""
    import numpy as np

    models_dir = predictor_env.MODEL_DIR
    model = _make_model(models_dir)
    names = _make_feature_names(models_dir)
    _sign(model)
    _sign(names)

    broken = MagicMock()
    broken.predict_proba.return_value = np.array([[0.0, 7.5]])
    loaded_names = [f"f{i}" for i in range(19)]   # load_model повертає список
    with patch.object(predictor_env, "load_model",
                      return_value=(broken, loaded_names)):
        with pytest.raises(RuntimeError, match="недопустиму ймовірність"):
            predictor_env.predict_win_probability(FEATURES)


# ── CLI: exit-коди ─────────────────────────────────────────────────────

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "verify_models.py"
SPEC = importlib.util.spec_from_file_location("verify_models", _SCRIPT)
verify_cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify_cli)


def _run_cli(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr("sys.argv", ["verify_models.py", *argv])
    return verify_cli.main()


def test_cli_fails_on_dummy(models_dir, monkeypatch, capsys):
    """Приймання: `verify_models.py` падає на dummy (exit 1)."""
    (models_dir / "best_model.pkl").write_bytes(b"")
    (models_dir / "feature_names.pkl").write_bytes(b"")

    assert _run_cli(monkeypatch) == 1
    assert "INVALID" in capsys.readouterr().out


def test_cli_passes_on_real_model(models_dir, monkeypatch, capsys):
    """Приймання: `verify_models.py` проходить на реальній моделі (exit 0)."""
    model = _make_model(models_dir)
    names = _make_feature_names(models_dir)
    _sign(model)
    _sign(names)

    assert _run_cli(monkeypatch) == 0
    out = capsys.readouterr().out
    assert "OK" in out


def test_cli_absent_is_zero_but_require_model_fails(models_dir, monkeypatch, capsys):
    """`absent` не фейлить (плановий стан), але `--require-model` — фейлить."""
    assert _run_cli(monkeypatch) == 0
    capsys.readouterr()
    assert _run_cli(monkeypatch, "--require-model") == 1
    assert "активної моделі немає" in capsys.readouterr().out
