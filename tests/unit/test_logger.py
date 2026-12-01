"""Логи: рівні, ротація, редакція секретів, явний статус Sentry (етап 16 PLAN_64).

Приймання етапу: «лог ≤ 10 МБ після 1000 запитів (або є ротація)» і
«нема рядків із ключами». Тут саме те, що робить це виконуваним:
конфіг ротації захищено тестом, рівень вивірено на трьох гілках,
редакція перевірена на реальних патернах, Sentry — явний статус замість
тихої відмови.
"""
import os
from pathlib import Path
from unittest.mock import patch

from src.logger import (
    LOG_LEVEL,
    LOG_RETENTION,
    LOG_ROTATION,
    SensitiveDataFilter,
    _init_sentry,
    _resolve_log_level,
    logger,
)


# ── Рівні: DEBUG локально, INFO у проді, явний пріоритет ────────────────


def test_log_level_production_is_info():
    with patch.dict(os.environ, {"LOG_LEVEL": "", "DP_SHW_ENV": "production"}):
        assert _resolve_log_level() == "INFO"


def test_log_level_development_is_debug():
    with patch.dict(os.environ, {"LOG_LEVEL": "", "DP_SHW_ENV": "development"}):
        assert _resolve_log_level() == "DEBUG"


def test_explicit_log_level_wins():
    with patch.dict(os.environ, {"LOG_LEVEL": "warning", "DP_SHW_ENV": "production"}):
        assert _resolve_log_level() == "WARNING"
    with patch.dict(os.environ, {"LOG_LEVEL": "bogus", "DP_SHW_ENV": "development"}):
        # Невідоме значення не ламає логування — повертаємось до дефолту середовища
        assert _resolve_log_level() == "DEBUG"


def test_logger_defaults_and_sinks():
    """Конфіг за замовчуванням + наявність усіх трьох сінків."""
    assert LOG_LEVEL in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
    assert LOG_ROTATION == "5 MB", "ротація має бути 5 МБ, а не прибрана"
    assert LOG_RETENTION == 5, "retention має бути 5 файлів, а не безмежне зростання"
    # stderr + app.log + errors.log
    assert len(logger._core.handlers) >= 3, "очікував щонайменше 3 сінки логера"


# ── Ротація працює насправді (не лише в конфігі) ───────────────────────


def test_rotation_actually_rotates(tmp_path):
    """Функціональний доказ: лог реально розрізається і старе стискається."""
    from loguru import logger as raw_logger

    path = tmp_path / "rot.log"
    # rotation приймає int у байтах ('200 bytes' loguru не розуміє)
    sink_id = raw_logger.add(path, rotation=200, retention=3, compression="zip")
    try:
        for i in range(40):
            raw_logger.info("рядок {:03d} для перевірки ротації логів", i)
        raw_logger.complete()

        # loguru називає ротовані файли rot.<timestamp>.log.zip (НЕ rot.log.*)
        rotated = [p for p in tmp_path.glob("rot.*") if p != path]
        assert rotated, f"ротація не спрацювала: {list(tmp_path.iterdir())}"
        # Ліміт: основний файл не має бути безмежним
        assert path.stat().st_size < 5000, f"основний лог виріс до {path.stat().st_size} байт"
    finally:
        raw_logger.remove(sink_id)


# ── Редакція секретів ──────────────────────────────────────────────────


def test_redaction_strips_realistic_secrets():
    # ШТУЧНІ ключі збираються КОНКАТЕНАЦІЄЮ навмисно: готові рядки на кшталт
    # "sk-" + 20+ символів збігались б із CI-гардом секретів (етап 13), бо
    # патерн гарда і патерн редакції — однакові. У тексті коду їх немає,
    # у runtime вони є і редакція мусить їх прибрати.
    samples = [
        "authorization: Bearer " + "sk-" + "abc123def456ghi789jkl",
        "api_key=" + "AIza" + "SyAbCdEfGhIjKlMnOpQrStUvWxYz123456",
        "MIMO_API_KEY: sk-" + "sdr-verysecretvalue1234567890",
        "password: " + "hunter2hunter2",
        "github token " + "ghp_" + "abcdefghij12345678901234567890123456",
        "OPENROUTER_API_KEY=" + "sk-or-v1-" + "abcdef1234567890abcdef1234567890",
    ]
    for sample in samples:
        redacted = SensitiveDataFilter.redact(sample)
        # Нічого схожого на справжній токен не має лишитись
        import re

        assert not re.search(r"sk-[A-Za-z0-9]{16,}", redacted), redacted
        assert not re.search(r"ghp_[A-Za-z0-9]{20,}", redacted), redacted
        assert "hunter2hunter2" not in redacted, redacted
        assert "Bearer [REDACTED]" in redacted or "REDACTED" in redacted, redacted


def test_redaction_keeps_benign_text():
    """Не зачіпаємо звичайний текст (URL, назви, коди помилок)."""
    msg = "Збір деталей: https://devpost.com/software/loadaware-task-allocation-for-x"
    assert SensitiveDataFilter.redact(msg) == msg


# ── Sentry: явні статуси, без тихих відмов ─────────────────────────────


def test_sentry_disabled_without_dsn():
    assert _init_sentry("") == "disabled"
    assert _init_sentry(None) == "disabled"


def test_sentry_rejects_non_sentry_dsn():
    """DSN від іншого хостингу НЕ ініціалізується мовчки — статус 'invalid-dsn'."""
    assert _init_sentry("https://abc@example.com/1") == "invalid-dsn"


def test_sentry_initialises_with_valid_dsn():
    """Синтаксично валідний DSN sentry.io → 'ok' (init не робить мережевих викликів)."""
    assert _init_sentry("https://0123456789abcdef0123456789abcdef@sentry.io/42") == "ok"
