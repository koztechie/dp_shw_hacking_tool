"""tests/test_predictor.py — Unit-тести для ML-предиктора."""
import hashlib
import pytest

from unittest.mock import patch



class TestPredictor:
    """Тести для src/ml/predictor.py."""

    # ЕТАП 27: ключ підпису береться з `artifact_guard.get_signing_key()`
    # (`SETTINGS.model_sign_key`), а НЕ з `os.getenv`. Раніше всі три тести
    # патчили `os.getenv` — і саме цей розрив (start.sh пише ключ у `.env`,
    # але не експортує його) робив валідну модель «підміненою»: підпис
    # ставився одним ключем, перевірка шукала інший -> 0.0 замість прогнозу.

    @staticmethod
    def _sign(path):
        import hmac

        from src.ml.artifact_guard import get_signing_key

        path.with_suffix(".sig").write_bytes(
            hmac.new(get_signing_key(), path.read_bytes(),
                     hashlib.sha256).digest()
        )

    def test_signing_key_comes_from_settings_not_env(self):
        """Гард одного джерела правди для ключа підпису."""
        from config.settings import SETTINGS

        from src.ml.artifact_guard import get_signing_key

        assert get_signing_key() == SETTINGS.model_sign_key.encode(), (
            "ключ підпису має йти з SETTINGS (pydantic: оточення > .env), "
            "а не з os.getenv — інакше підпис і перевірка розходяться"
        )

    def test_verify_model_integrity_missing_signature(self, tmp_path):
        """Якщо підпис відсутній, піднімається RuntimeError."""
        import joblib

        from src.ml.predictor import _safe_model_load

        model_file = tmp_path / "model.pkl"
        joblib.dump({"status": "ok"}, model_file)

        with pytest.raises(RuntimeError, match="Підпис моделі не валідний"):
            _safe_model_load(model_file)

    def test_verify_model_integrity_valid_signature(self, tmp_path):
        """Перевірка збігу HMAC підпису з ЄДИНИМ ключем."""
        import joblib

        from src.ml.predictor import _safe_model_load

        model_file = tmp_path / "model.pkl"
        joblib.dump({"status": "ok"}, model_file)
        self._sign(model_file)

        result = _safe_model_load(model_file)
        assert result == {"status": "ok"}

    def test_verify_model_integrity_tampered(self, tmp_path):
        """Якщо файл скомпрометовано ПІСЛЯ підпису, піднімається RuntimeError."""
        import joblib

        from src.ml.predictor import _safe_model_load

        model_file = tmp_path / "model.pkl"
        joblib.dump({"status": "ok"}, model_file)
        self._sign(model_file)

        # Змінюємо файл після підпису
        model_file.write_bytes(b"tampered data")

        with pytest.raises(RuntimeError, match="Підпис моделі не валідний"):
            _safe_model_load(model_file)

    def test_wrong_key_is_rejected(self, tmp_path):
        """Підпис ІНШИМ ключем (саме так працював старий `os.getenv`-підхід)
        має відкидатися — інакше «хто завгодно міг підписати»."""
        import hmac

        import joblib

        from src.ml.predictor import _safe_model_load

        model_file = tmp_path / "model.pkl"
        joblib.dump({"status": "ok"}, model_file)
        model_file.with_suffix(".sig").write_bytes(
            hmac.new(b"some-other-key", model_file.read_bytes(),
                     hashlib.sha256).digest()
        )

        with pytest.raises(RuntimeError, match="Підпис моделі не валідний"):
            _safe_model_load(model_file)

    def test_predict_returns_float(self, monkeypatch, tmp_path):
        """`predict_win_probability` повертає float у [0, 1], навіть без моделі.

        **Відновлено на етапі 28:** цей тест був видалений випадково під
        час переписування `TestPredictor` в етапі 27 (я замінив увесь клас
        новою версією й не переніс останній тест). Він охороняє контракт
        етапа 27: відсутність моделі -> чесні `0.5`, а НЕ вигадані `0.0`.

        `MODEL_PATH` підміняємо на неіснуючий шлях, бо в тестах він дивиться
        на СПРАВЖНІЙ `data/models` (константа рівня модуля, її не чіпає
        `redirect_models_dir`) — без підміни результат залежав би від того,
        чи локально зараз навчена модель.
        """
        import src.ml.predictor as pred

        monkeypatch.setattr(pred, "MODEL_PATH", tmp_path / "nope.pkl")

        from src.ml.predictor import predict_win_probability

        result = predict_win_probability({
            "title": "Test Project",
            "uses_sponsor_tech": True,
            "tech_count": 5,
            "has_social_angle": True,
            "description_length": 500,
            "has_github": True,
        })

        assert isinstance(result, float)
        assert 0.0 <= result <= 1.0
        # Етап 27: «моделі немає» = чесне «не знаю», а не «точно програє»
        assert result == 0.5


class TestURLValidation:
    """Тести для SSRF-захисту."""

    def test_valid_devpost_url(self):
        from src.api.routes_analyze import is_safe_devpost_url
        assert is_safe_devpost_url("https://devpost.com/hackathon") is True
        assert is_safe_devpost_url("https://calhacks.devpost.com/") is True

    def test_rejects_http(self):
        from src.api.routes_analyze import is_safe_devpost_url
        assert is_safe_devpost_url("http://devpost.com/") is False

    def test_rejects_ip(self):
        from src.api.routes_analyze import is_safe_devpost_url
        assert is_safe_devpost_url("https://192.168.1.1/") is False
        assert is_safe_devpost_url("https://127.0.0.1:8000/") is False

    def test_rejects_other_domains(self):
        from src.api.routes_analyze import is_safe_devpost_url
        assert is_safe_devpost_url("https://evil.com/devpost") is False
        assert is_safe_devpost_url("https://devpost.com.evil.com/") is False

    def test_rejects_idn_homograph(self):
        from src.api.routes_analyze import is_safe_devpost_url
        assert is_safe_devpost_url("https://dеvpost.com/") is False  # кирилична 'е'
