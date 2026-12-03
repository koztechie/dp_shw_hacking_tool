import sys
import uuid
import json
import joblib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

import duckdb
from src.logger import logger
from config.settings import DB_PATH, SETTINGS

try:
    import sentry_sdk
except ImportError:
    sentry_sdk = None

def log_experiment(model_name: str, params: dict, metrics: dict,
                   model_obj=None, hypothesis: str = "",
                   model_path=None) -> str:
    """Зберігає рядок експерименту: ГІПОТЕЗА -> РЕЗУЛЬТАТ (етап 36).

    **Чому `hypothesis` — окреме поле:** раніше в `experiments` були лише
    `hyperparameters` (параметри) і `metrics` (числа). Але «що я намагався
    довести?» — інше питання, ніж «які поставив гвинтики?». Без гіпотези
    історія експериментів — просто набір чисел, і неможливо відповісти
    «чи справдилась гіпотеза» — тобто цикл навчання не замикається.

    **Чому `model_path` передається, а не дампиться тут:** раніше функція
    сама писала модель у `registry/` через звичайний `joblib.dump` — БЕЗ
    підпису. Це суперечило етапу 35 (registry = підписані моделі для
    відкату) і створювало ДРУГУ копію тієї самої моделі: `log_experiment`
    писав одну, `champion.archive_model` — іншу. Тепер шлях передається
    ззовні; якщо не передано — архівуємо самі, але через
    `archive_model` (підпис + метадані), а не голий `joblib.dump`.

    `model_obj` — для зворотної сумісності; він використовується лише
    якщо `model_path` не передано.
    """
    run_id = str(uuid.uuid4())

    if model_path is None:
        # Архівуємо через champion — інакше в `registry/` потрапить
        # непідписаний файл, який виглядатиме як «модель», а відкат за
        # ним буде неможливий (підпис не збігався б).
        from src.ml.champion import archive_model

        model_path = archive_model(
            Path(SETTINGS.models_dir), model_obj, None,
            metrics=metrics, tag=model_name,
        )

    try:
        con = duckdb.connect(DB_PATH)
        con.execute("""
            INSERT INTO experiments
            (run_id, model_name, hyperparameters, metrics, model_path, hypothesis)
            VALUES (?, ?, ?, ?, ?, ?)
        """, [
            run_id,
            model_name,
            json.dumps(params, ensure_ascii=False),
            json.dumps(metrics, ensure_ascii=False),
            str(model_path),
            hypothesis or None,
        ])
        logger.info(
            f"📊 Експеримент залоговано! Run ID: {run_id} | "
            f"гіпотеза: {hypothesis or '—'} | Metrics: {metrics}"
        )
    except Exception as e:
        logger.error(f"Помилка запису експерименту в БД: {e}")
    finally:
        if 'con' in locals(): con.close()

    return run_id

def generate_weekly_report():
    """Automated Reporting: аналізує експерименти та відправляє звіт у Sentry."""
    try:
        con = duckdb.connect(DB_PATH, read_only=True)
        # Витягуємо експерименти за останні 7 днів
        df = con.execute("""
            SELECT run_id, model_name, metrics, timestamp 
            FROM experiments 
            WHERE timestamp >= current_date - INTERVAL 7 DAY
            ORDER BY timestamp DESC
        """).fetchdf()
    except Exception as e:
        logger.error(f"Помилка генерації звіту: {e}")
        return
    finally:
        if 'con' in locals(): con.close()
        
    if df.empty:
        logger.info("Немає нових експериментів для звіту.")
        return
        
    report = f"📈 Щотижневий звіт якості моделей (MLOps)\nПроведено експериментів: {len(df)}\n\n"
    for _, row in df.iterrows():
        report += f"[{row['timestamp']}] {row['model_name']} -> {row['metrics']}\n"
        
    logger.info(report)
    if sentry_sdk:
        sentry_sdk.capture_message(report, level="info")
        logger.info("Звіт успішно надіслано в Sentry.")

if __name__ == "__main__":
    generate_weekly_report()
