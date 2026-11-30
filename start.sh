#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

# ── Swap 2GB (захист від OOM на 6GB RAM) ──────────────────────
if [ ! -f /swapfile ]; then
    echo "⚙️  Створення 2GB swap файлу..."
    if command -v sudo &>/dev/null && sudo -n true 2>/dev/null; then
        sudo fallocate -l 2G /swapfile
        sudo chmod 600 /swapfile
        sudo mkswap /swapfile
    else
        echo "⚠️  sudo недоступний без пароля. Пропускаю створення swap."
    fi
fi
# Активуємо swap, якщо ще не активний (не падаємо при помилці)
if [ -f /swapfile ] && ! swapon --show=NAME --noheadings | grep -q '/swapfile'; then
    sudo swapon /swapfile 2>/dev/null || echo "⚠️  Не вдалося активувати swap (можливо, вже активний)."
fi

# ── Обмеження пам'яті ─────────────────────────────────────────
# 8GB віртуального простору (numpy/scipy/xgboost резервують багато)
ulimit -v 8388608 2>/dev/null || true
export PYTHONDONTWRITEBYTECODE=1
# НЕ встановлюємо PYTHONMALLOC=malloc — pymalloc ефективніший

# ── Перевірка python3 ─────────────────────────────────────────
if ! command -v python3 &>/dev/null; then
    echo "❌ python3 не знайдено. Встановіть: sudo apt install python3 python3-venv"
    exit 1
fi

# ── Антикрихкість: venv (етап 4 PLAN_64) ────────────────────
# Залежності встановлюються ЛИШЕ якщо середовища немає або воно пошкоджене.
# Джерело правди — requirements.lock.txt (відтворюваний набір, див. його шапку).
REQUIREMENTS_LOCK="requirements.lock.txt"
REQUIREMENTS_RAW="requirements.txt"

if [ ! -f "$REQUIREMENTS_LOCK" ] && [ ! -f "$REQUIREMENTS_RAW" ]; then
    echo "❌ Ні $REQUIREMENTS_LOCK, ні $REQUIREMENTS_RAW не знайдено у $(pwd)"
    exit 1
fi

venv_ok() {
    [ -x "venv/bin/python" ] && ./venv/bin/python -c "import fastapi" 2>/dev/null
}

if ! venv_ok; then
    if [ ! -x "venv/bin/python" ]; then
        echo "🔧 Створення віртуального середовища (Python 3.12)..."
        if command -v uv &>/dev/null; then
            uv venv --python 3.12 venv
        else
            python3 -m venv venv
        fi
    fi

    echo "📦 Встановлення залежностей (лише при потребі)..."
    if [ -f "$REQUIREMENTS_LOCK" ] && command -v uv &>/dev/null; then
        uv pip install --python venv/bin/python -r "$REQUIREMENTS_LOCK"
    elif [ -x "venv/bin/pip" ] && [ -f "$REQUIREMENTS_RAW" ]; then
        ./venv/bin/pip install -q -r "$REQUIREMENTS_RAW"
    else
        echo "❌ Немає чим встановлювати залежності (потрібен uv або pip у venv)."
        echo "   Підказка: pipx install uv"
        exit 1
    fi

    if ! venv_ok; then
        echo "❌ Залежності не встановилися. Спробуйте вручну:"
        echo "   uv pip install --python venv/bin/python -r $REQUIREMENTS_LOCK"
        exit 1
    fi
    echo "✅ Залежності встановлено."
else
    echo "✅ venv готовий — перевірка пройшла (перевстановлення не потрібне)"
fi

# ── Перевірка .env (одне джерело правди: .env.example) ─────────
if [ ! -f ".env" ]; then
    echo "⚠️  Файл .env відсутній."
    if [ -f ".env.example" ]; then
        cp .env.example .env
        if command -v openssl &>/dev/null; then
            for key in MODEL_SIGN_KEY CSRF_SECRET API_SECRET_KEY; do
                sed -i "s|^${key}=.*|${key}=$(openssl rand -hex 32)|" .env
            done
            echo "✅ Створено .env з .env.example, секрети згенеровано випадково."
        else
            echo "✅ Створено .env з .env.example."
            echo "   ⚠️  openssl не знайдено: заповніть MODEL_SIGN_KEY, CSRF_SECRET,"
            echo "      API_SECRET_KEY вручну (≥32 символів), інакше старт зупиниться."
        fi
        echo "   За потреби додайте MIMO_API_KEY (рівень 2 каскаду ШІ)."
    else
        echo "   Немає ні .env, ні .env.example — створіть .env вручну."
    fi
fi

# ── Ініціалізація БД ──────────────────────────────────────────
./venv/bin/python -c "from src.db import init_db; init_db()" 2>/dev/null || true

# ── Запуск ────────────────────────────────────────────────────
echo "====================================================="
echo "⚡ DP_SHW_Hacking_Tool запускається..."
echo "📊 Відкрий браузер: http://127.0.0.1:8000"
echo "🛑 Зупинка: Ctrl+C"
echo "====================================================="

exec ./venv/bin/python -m uvicorn src.api.main:app \
    --host 127.0.0.1 \
    --port 8000 \
    --workers 1 \
    --limit-max-requests 1000 \
    --limit-max-requests-jitter 50 \
    --h11-max-incomplete-event-size 8190 \
    --timeout-keep-alive 5 \
    --log-level info
# Етап 4 PLAN_64: --limit-request-line і --limit-request-field_size не існують
# в uvicorn 0.49+ — скрипт падав одразу після запуску з "No such option".
# Захист від завеликих заголовків дає --h11-max-incomplete-event-size 8190.
