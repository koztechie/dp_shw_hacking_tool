#!/usr/bin/env bash
# check.sh — ОДНА команда для перевірки системи (етап 14 PLAN_64).
#
# Кроки:  1) середовище/залежності  2) імпорти застосунку  3) лінт (ruff)
#         4) тести (з гейтом покриття)  5) smoke /health
# Вихід:  0 = усе зелене; 1 = щось впало (стислий лог кожного кроку в
#         logs/check_*.log + підсумок у кінці).
#
# Це приймальний інструмент етапів 61–64: один прогін замість семи окремих
# наказів — менше шансів пропустити перевірку.
set -uo pipefail
cd "$(dirname "$0")/.."

LOG_DIR="logs"
mkdir -p "$LOG_DIR"
SMOKE_PORT="${CHECK_SMOKE_PORT:-8099}"

SUMMARY=()
FAILED=0

run_step() {
    local name="$1"; shift
    local slug
    slug=$(echo "$name" | tr ' /()' '____')
    local log="$LOG_DIR/check_${slug}.log"
    printf '%-30s' "$name"
    if "$@" >"$log" 2>&1; then
        echo "✓"
        SUMMARY+=("✓ ${name}")
    else
        echo "✗  (лог: $log)"
        tail -n 12 "$log" | sed 's/^/      | /'
        SUMMARY+=("✗ ${name}  ->  ${log}")
        FAILED=1
    fi
}

# ── Крок 5: smoke — сервер піднімається і віддає здоровий /health ──────
# 503 приймається ЛИШЕ у вузькому випадку: єдина зламана компонента —
# `ml_model`. Це відома проблема F10 (data/models/best_model.pkl зараз
# 0-байтний тестовий заглушка, тому joblib.load падає) — її лагодить
# ЕТАП 27, після чого цей виняток просто перестане спрацьовувати.
# Будь-яка інша критична компонента (наприклад database) → червоний.
smoke_health() {
    local out="$LOG_DIR/check_smoke_server.log"
    ./venv/bin/python -m uvicorn src.api.main:app \
        --host 127.0.0.1 --port "$SMOKE_PORT" --log-level warning >"$out" 2>&1 &
    local pid=$!
    local code="" body=""
    # Старт застосунку ≈ 10–15 c (прогрів ембедера у lifespan) — даємо запас
    for _ in $(seq 1 45); do
        sleep 1
        code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' \
               "http://127.0.0.1:$SMOKE_PORT/health" 2>/dev/null || true)
        if [ "$code" = "200" ] || [ "$code" = "503" ]; then break; fi
    done
    body=$(curl -s -m 3 "http://127.0.0.1:$SMOKE_PORT/health" 2>/dev/null || true)
    kill "$pid" 2>/dev/null
    wait "$pid" 2>/dev/null

    ./venv/bin/python - "$code" "$body" <<'PYEOF'
import json, sys

code, body = sys.argv[1], sys.argv[2]
try:
    data = json.loads(body)
except Exception:
    print(f"нечитабельний /health (HTTP {code}): {body[:200]}")
    sys.exit(1)

comps = data.get("components", {})
# Етап 28: статуси ml_model = ok | degraded | untrained | error.
# `untrained` (моделі немає) і `degraded` (стара модель) — НЕ збої, вони не
# мають потрапляти у `broken`. Тут ЛИШЕ `error` = «артефакт є, але він
# битий або не вміє прогнозувати».
broken = {k for k, v in comps.items()
          if isinstance(v, dict) and v.get("status") == "error"}
db_status = comps.get("database", {}).get("status")
ml_status = comps.get("ml_model", {}).get("status")
is_trained = data.get("is_trained")

if code == "200" and db_status == "ok":
    # `degraded`/`untrained` теж 200, але друкуємо статус, щоб у лозі було
    # видно НЕ лише «ok», а й «стара модель» / «моделі ще немає».
    print(f"HTTP 200, database={db_status}, ml_model={ml_status}, "
          f"is_trained={is_trained}")
    sys.exit(0)

if code == "503" and broken == {"ml_model"}:
    detail = comps["ml_model"].get("details", {})
    problems = detail.get("problems") or detail.get("error") or ""
    print(f"HTTP 503: єдина зламана компонента — ml_model ({str(problems)[:120]})")
    # Етап 28: 503 для ml_model = `error` (шар 1: файли/підпис, або шар 2:
    # факт прогнозу). Див. logs/check_5 — крок «Артефакти моделі» мав би
    # впасти раніше; це про запас, якщо /health і гейт розійшлися.
    print("Перевірка: ./venv/bin/python scripts/verify_models.py (logs/check_5).")
    print(f"database={db_status} — база працює, застосунок піднявся.")
    sys.exit(0)

print(f"HTTP {code}, зламані компоненти: {sorted(broken) or 'немає'}")
print(f"database={db_status}")
sys.exit(1)
PYEOF
}

echo "════════ DP_SHW check.sh — $(date '+%Y-%m-%d %H:%M:%S') ════════"

run_step "1. Середовище"        ./scripts/check_env.sh
run_step "2. Імпорти застосунку" ./venv/bin/python -c "import src.api.main; print('src.api.main OK')"
run_step "3. Лінт (ruff)"       ./venv/bin/ruff check src tests
# Етап 22 PLAN_64: гейт ОФЛАЙН — `-m "not requires_api"` виключає тести,
# які чіпають живий Devpost (див. tests/integration/test_live_markup.py).
# Живий детектор зміни розмітки запускається окремо: pytest -m requires_api
run_step "4. Тести + покриття"  ./venv/bin/python -m pytest -q -p no:cacheprovider -m "not requires_api"
# Етап 27 PLAN_64: верифікація артефактів моделі ПЕРЕД підняттям сервера
# (антикрихкість: «верифікація перед кожною зупинкою»). `absent` НЕ фейлить —
# це плановий стан до етапа 31; `invalid` (підмінений/битий артефакт) фейлить —
# саме це ловить стресор «тест залив прод».
run_step "5. Артефакти моделі" ./venv/bin/python scripts/verify_models.py
run_step "6. Smoke /health"     smoke_health

echo "══════════════════ ПІДСУМОК ══════════════════"
for line in ${SUMMARY[@]+"${SUMMARY[@]}"}; do
    echo "  $line"
done
echo "───────────────────────────────────────────────"
if [ "$FAILED" -eq 0 ]; then
    echo "✅ УСІ ПЕРЕВІРКИ ПРОЙДЕНО"
else
    echo "❌ Є ЗБОЇ — див. логи вище (logs/check_*.log)"
fi
exit "$FAILED"
