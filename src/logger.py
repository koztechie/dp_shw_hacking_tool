import os
import re
import sys
from pathlib import Path

from loguru import logger

# Гарантуємо правильні шляхи імпорту
PROJECT_ROOT = Path(__file__).resolve().parent.parent

from config.settings import SETTINGS  # noqa: E402


# ==========================================
# 🛡️ АНТИКРИХКИЙ ФІЛЬТР ЧУТЛИВИХ ДАНИХ
# ==========================================
class SensitiveDataFilter:
    """Видаляє API-ключі та паролі з логів до того, як вони будуть збережені."""
    SENSITIVE_PATTERNS = [
        (r'Bearer\s+[A-Za-z0-9\-_.]+', 'Bearer [REDACTED]'),
        (
            r'(?:api[_-]?key|MIMO_API_KEY|OPENROUTER_API_KEY)\s*[=:]\s*["\']?[A-Za-z0-9\-_.]{10,}["\']?',
            'API_KEY=[REDACTED]'
        ),
        (r'password\s*[=:]\s*["\']?[^\s,"\'"}]+["\']?', 'password=[REDACTED]'),
        (r'secret\s*[=:]\s*["\']?[^\s,"\'"}]+["\']?', 'secret=[REDACTED]'),
        (r'sk-[a-zA-Z0-9]{20,}', 'sk-[REDACTED]'),
        (r'sk-or-v1-[a-zA-Z0-9]{20,}', 'sk-or-v1-[REDACTED]'),
        (r'tp-[a-zA-Z0-9]{20,}', 'tp-[REDACTED]'),
        (r'ghp_[a-zA-Z0-9]{36,}', 'ghp_[REDACTED]'),  # GitHub tokens
        (r'xox[baprs]-[a-zA-Z0-9\-]+', 'xox-[REDACTED]'),  # Slack tokens
    ]

    @classmethod
    def redact(cls, message: str) -> str:
        msg = str(message)
        for pattern, replacement in cls.SENSITIVE_PATTERNS:
            msg = re.sub(pattern, replacement, msg, flags=re.IGNORECASE)
        return msg


def redact_secrets(record):
    """Метод-патчер для Loguru, який ФАКТИЧНО змінює текст повідомлення."""
    record["message"] = SensitiveDataFilter.redact(record["message"])


# Застосовуємо глобальний патч до логера
logger = logger.patch(redact_secrets)

SENTRY_PII_ENABLED = os.getenv("SENTRY_PII_ENABLED", "false").lower() == "true"

# ==========================================
# Рівні та ротація (етап 16 PLAN_64)
# ==========================================
# DEBUG локально (DP_SHW_ENV=development), INFO у проді; явний LOG_LEVEL
# має пріоритет. Ротація винесена в константи, щоб тест міг її перевірити
# (гард від тихого повернення «росте без обмеження»).
_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def _resolve_log_level() -> str:
    explicit = (os.getenv("LOG_LEVEL") or "").strip().upper()
    if explicit in _VALID_LOG_LEVELS:
        return explicit
    if os.getenv("DP_SHW_ENV", "production").lower() == "development":
        return "DEBUG"
    return "INFO"


LOG_LEVEL = _resolve_log_level()
LOG_ROTATION = os.getenv("LOG_ROTATION", "5 MB")
LOG_RETENTION = int(os.getenv("LOG_RETENTION", "5"))

def _init_sentry(dsn: str) -> str:
    """Ініціалізує Sentry. Повертає статус, щоб виклик ніколи не «мовчки» падав.

    Статуси: 'ok' | 'disabled' (нема DSN) | 'invalid-dsn' | 'no-sdk' | 'error:…'
    Виняток ніколи не поширюється назад — логування має продовжуватись.
    """
    if not dsn:
        return "disabled"
    if "sentry.io" not in dsn:
        return "invalid-dsn"
    try:
        import sentry_sdk
        from sentry_sdk.integrations.loguru import LoguruIntegration

        sentry_sdk.init(
            dsn=dsn,
            integrations=[LoguruIntegration()],
            send_default_pii=SENTRY_PII_ENABLED,
            traces_sample_rate=0.1 if not SENTRY_PII_ENABLED else 1.0,  # Зменшуємо навантаження
            profiles_sample_rate=0.0,  # Профілювання вимикаємо на AMD A4
            environment=os.getenv("DP_SHW_ENV", "local"),
            before_send=lambda event, hint: None if event.get("level") == "debug" else event
        )
        return "ok"
    except ImportError:
        return "no-sdk"
    except Exception as e:
        return f"error:{type(e).__name__}: {e}"


# Ініціалізація Sentry ВИКЛИКАЄТЬСЯ НИЖЧЕ — після налаштування сінків,
# інакше її статусний рядок потрапляв би лише в консоль і зникав разом із
# дефолтним хендлером `logger.remove()` (етап 16 PLAN_64). Див. `_init_sentry`.

# Конфігурація логера
LOG_PATH = SETTINGS.log_path
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logger.remove()

logger.add(
    sys.stderr,
    format=(
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level:<8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    ),
    level=LOG_LEVEL
)

logger.add(
    str(LOG_PATH),
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {name}:{function}:{line} - {message}",
    level=LOG_LEVEL,
    rotation=LOG_ROTATION,
    retention=LOG_RETENTION,
    compression="zip",
    encoding="utf-8",
    backtrace=False,
    diagnose=False,
    enqueue=True
)

# Окремий файл для помилок
logger.add(
    str(LOG_PATH.parent / "errors.log"),
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {name}:{function}:{line} - {message}",
    level="ERROR",
    rotation=LOG_ROTATION,
    retention=LOG_RETENTION,
    compression="zip",
    encoding="utf-8",
    backtrace=False,
    diagnose=False,
    enqueue=True
)

# Ініціалізація Sentry (ПІСЛЯ сінків — щоб статус писався у файли логів).
# Кожен статус має ЯВНИЙ рядок — без тихих відмов (етап 16 PLAN_64).
_sentry_status = _init_sentry(SETTINGS.sentry_dsn)
if _sentry_status == "ok":
    logger.info(f"📡 Sentry SDK успішно ініціалізовано (PII Protected={not SENTRY_PII_ENABLED}).")
elif _sentry_status == "disabled":
    logger.info("ℹ️ Sentry вимкнено (SENTRY_DSN порожній): помилки лишаються тільки в логах.")
elif _sentry_status == "invalid-dsn":
    logger.warning("⚠️ SENTRY_DSN задано, але не схожий на sentry.io — Sentry НЕ увімкнено. Перевірте DSN.")
elif _sentry_status == "no-sdk":
    logger.warning("⚠️ sentry_sdk не встановлено, логування помилок у Sentry вимкнено.")
else:  # error:…
    logger.error(f"❌ {_sentry_status} — працюємо без Sentry, логування продовжується.")

logger.info("✅ Logger ініціалізовано з ротацією та cleanup")
