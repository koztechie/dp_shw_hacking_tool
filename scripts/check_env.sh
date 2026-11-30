#!/usr/bin/env bash
# check_env.sh — гард середовища (етап 3 PLAN_64).
# Перевіряє, що venv живий, правильний і не зіпсований залежностями.
# Виклик: ./scripts/check_env.sh        (exit 0 = все гаразд)
# Відновлення: див. шапку requirements.lock.txt
set -uo pipefail
cd "$(dirname "$0")/.."

PY="venv/bin/python"
FAIL=0
ok()  { printf '  \033[32m✓\033[0m %s\n' "$1"; }
bad() { printf '  \033[31m✗\033[0m %s\n' "$1"; FAIL=1; }
hint() { printf '         → %s\n' "$1"; }

echo "── Середовище ──────────────────────────────────────"
if [ ! -x "$PY" ]; then
    bad "venv/bin/python відсутній"
    hint "uv venv --clear --python 3.12 venv && uv pip install --python venv/bin/python -r requirements.lock.txt"
    exit 1
fi

V=$("$PY" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')
case "$V" in
    3.12.*) ok "Python $V" ;;
    *)      bad "Python $V (очікується 3.12.x)"; hint "uv venv --clear --python 3.12 venv" ;;
esac

echo "── Ключові імпорти ────────────────────────────────"
"$PY" - <<'PYEOF' || FAIL=1
import importlib, sys
mods = [
    ("duckdb", "БД"), ("fastapi", "API"), ("sklearn", "ML"),
    ("xgboost", "ML"), ("sentence_transformers", "semantic-ознаки"),
    ("pytest", "тести"), ("pytest_cov", ""), ("pytest_timeout", ""),
    ("pandas", ""), ("numpy", ""), ("openai", "ШІ-клієнт"),
    ("loguru", "логи"), ("sentry_sdk", "моніторинг"), ("httpx", ""),
    ("bs4", "скрапер"), ("jinja2", "шаблони"), ("tenacity", ""),
    ("jsonschema", "валідація ШІ"), ("optuna", "гіперпараметри"),
    ("imblearn", "дисбаланс"), ("slowapi", ""), ("magic", "MIME"),
    ("cryptography", "підпис моделей"), ("joblib", ""),
]
failed = []
for name, why in mods:
    try:
        importlib.import_module(name)
        print(f"  \033[32m✓\033[0m {name}" + (f"  ({why})" if why else ""))
    except Exception as e:
        print(f"  \033[31m✗\033[0m {name}: {type(e).__name__}: {e}")
        failed.append(name)
sys.exit(1 if failed else 0)
PYEOF
[ $? -ne 0 ] && FAIL=1

echo "── Захист від SIGILL (процесор без AVX2) ─────────"
RES=$("$PY" -c "import duckdb; print(duckdb.sql('select 42').fetchone()[0])" 2>&1)
if [ "$RES" = "42" ]; then
    ok "duckdb.sql('select 42') -> 42"
else
    bad "duckdb не виконує SQL: $RES"
    hint "duckdb 2.x вимагає AVX2 — тримайте duckdb<2 (закріплено в lock)"
fi

echo "── torch: лише CPU ───────────────────────────────"
TORCH=$("$PY" -c "import torch; print(torch.__version__, torch.version.cuda)" 2>/dev/null)
case "$TORCH" in
    *+cpu*None*) ok "torch $TORCH" ;;
    *)           bad "torch '$TORCH' — очікується збірка +cpu без CUDA"
                 hint "uv pip install --python venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch" ;;
esac

echo "── Lock-файл ─────────────────────────────────────"
if [ -f requirements.lock.txt ]; then
    if command -v uv >/dev/null 2>&1; then
        if uv pip install --python "$PY" --dry-run -r requirements.lock.txt >/dev/null 2>&1; then
            ok "venv відповідає requirements.lock.txt"
        else
            bad "venv розійшовся з requirements.lock.txt"
            hint "uv pip install --python venv/bin/python -r requirements.lock.txt"
        fi
    else
        echo "  – uv не знайдено, перевірку lock-файлу пропущено"
    fi
else
    bad "requirements.lock.txt відсутній"
fi

echo "── .env.example ↔ config/settings.py ───────"
if out=$("$PY" -m pytest tests/unit/test_env_template.py -q -p no:cacheprovider --no-header -o addopts="" 2>&1); then
    ok "шаблон середовища відповідає налаштуванням"
else
    bad "розбіжність .env.example ↔ config/settings.py"
    echo "$out" | tail -8 | sed 's/^/         /'
fi

echo "───────────────────────────────────────────────────"
if [ "$FAIL" -eq 0 ]; then
    echo "Середовище: \033[32mOK\033[0m"
else
    echo "Середовище: \033[31mЗБІЙ\033[0m — див. підказки вище"
fi
exit "$FAIL"
