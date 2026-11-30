#!/bin/bash
# Запуск із відкриттям браузера (GUI-обгортка над start.sh).
# Логіка старту живе ВИКЛЮЧНО в start.sh — один шлях запуску (етап 6 PLAN_64).
cd "$(dirname "$0")" || { echo "❌ Папку не знайдено"; exit 1; }

echo "========================================="
echo "  DP_SHW_Hacking_Tool — запуск..."
echo "========================================="
echo ""

./start.sh &
SERVER_PID=$!

# Чекаємо, поки сервер підніметься, і відкриваємо браузер
for _ in $(seq 1 15); do
    sleep 1
    if curl -s -m 2 -o /dev/null http://127.0.0.1:8000/ping; then
        xdg-open http://127.0.0.1:8000 2>/dev/null
        break
    fi
done

wait $SERVER_PID
EXIT_CODE=$?

echo ""
echo "========================================="
if [ $EXIT_CODE -ne 0 ]; then
    echo "❌ Сервер завершився з помилкою (код: $EXIT_CODE)"
else
    echo "✅ Сервер зупинено"
fi
echo "========================================="
read -p "Натисни Enter для виходу..."
