"""Гард «одне джерело правди» для середовища (етап 6 PLAN_64).

Чому це тест, а не скрипт: він має працювати в CI без окремого кроку
(де venv немає), а локально його дублює `scripts/check_env.sh`.
"""
import re
from pathlib import Path

from config.settings import Settings

ROOT = Path(__file__).resolve().parents[2]

# Змінні, які читаються напряму через os.getenv, а не через поле Settings
ALLOWED_EXTRA = {
    "ENV",
    "MIMO_API_KEY_ENCRYPTED",
    "OPENROUTER_API_KEY_ENCRYPTED",
    # Логи (етап 16 PLAN_64)
    "LOG_LEVEL",
    "LOG_ROTATION",
    "LOG_RETENTION",
}


def _example_names() -> set:
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    # Ловить і активні, і закоментовані рядки виду KEY=...
    return set(re.findall(r"^#?\s*([A-Z0-9_]+)=", text, re.M))


def test_env_example_matches_settings():
    """Кожна змінна Settings є в шаблоні, і в шаблоні немає фантомів."""
    fields = {name.upper() for name in Settings.model_fields}
    mentioned = _example_names()

    unknown = sorted(mentioned - fields - ALLOWED_EXTRA)
    assert not unknown, (
        f".env.example містить змінні, яких немає в config/settings.py: {unknown}"
    )

    missing = sorted(fields - mentioned)
    assert not missing, (
        f"У .env.example не вистачає змінних з config/settings.py: {missing}"
    )


def test_no_gemini_phantom():
    """GEMINI_API_KEY прибрано: «fallback» лише ховав порожній ключ."""
    settings_src = (ROOT / "config" / "settings.py").read_text(encoding="utf-8")
    # Ловимо саме використання, а не згадку в коментарі-обґрунтуванні
    assert 'env="GEMINI_API_KEY"' not in settings_src
    assert "SETTINGS.gemini_api_key" not in settings_src
    assert "settings.gemini_api_key" not in settings_src


def test_required_secrets_documented():
    """Обов'язкові секрети згадані в шаблоні (інакше старт зупиниться)."""
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for key in ("MODEL_SIGN_KEY", "CSRF_SECRET", "API_SECRET_KEY"):
        assert re.search(rf"^{key}=", text, re.M), f"{key} відсутній у .env.example"
        assert key in text
