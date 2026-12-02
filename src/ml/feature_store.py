import hashlib
import sys
from pathlib import Path
from datetime import datetime
import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

from config.settings import DB_PATH
from config.features import DB_FEATURE_COLUMNS, PROJECT_FEATURE_COLUMNS, FEATURE_TARGET
from src.logger import logger
try:
    import sentry_sdk
except ImportError:
    sentry_sdk = None

STORE_DIR = PROJECT_ROOT / "data" / "feature_store"
STORE_DIR.mkdir(parents=True, exist_ok=True)

class LightweightFeatureStore:
    """
    Антикрихка альтернатива Feast/Tecton.
    Забезпечує Feature Versioning (через Parquet) та Data Quality Monitoring.
    """
    def __init__(self):
        self.db_path = DB_PATH

    # Той самий запит і для хешу, і для запису: інакше ми б могли
    # обчислити хеш за одним набором даних, а записати — за іншим.
    SNAPSHOT_QUERY = """
        SELECT f.*, p.is_winner
        FROM features f
        JOIN projects p ON f.project_id = p.id
    """

    @staticmethod
    def _content_hash(df: pd.DataFrame) -> str:
        """SHA-256 вмісту датасету — не метаданих.

        **Чому вмісту, а не `count`/`max(scraped_at)` (етап 29):** тільки хеш
        від самих значень гарантує, що зміна будь-якої клітинки (наприклад,
        перерахунок `novelty_score`) дасть інший хеш. Статистика може
        залишитись тією самою, коли дані вже змінились.

        `to_csv(index=False)` — навмисно простий універсальний спосіб:
        `df.to_parquet()` потребує `pyarrow`, якого НЕМАЄ в жодному файлі
        залежностей (виміряно в етапі 23), а `hash_pandas_object` не
        гарантує стабільності між версіями pandas.
        """
        payload = df.to_csv(index=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def snapshot_features(self) -> str:
        """Parquet-зліпок фіч, що ОНОВЛЮЄТЬСЯ ЛИШЕ при зміні даних (етап 29).

        Раніше кожен виклик створював НОВИЙ файл за часовою міткою
        (`features_v_YYYYmmdd_HHMMSS.parquet`) — це «копія щоуту», а не
        версіонування: 11 викликів на тих самих даних дали 11 ідентичних
        файлів по 179 КБ (виміряно в `data/feature-store/`, липень 2026).

        Тепер назва містить **хеш вмісту**: ті самі дані -> той самий
        файл (нічого не перестворюється), змінені дані -> новий файл
        (історія версій зберігається). Дублікати фізично неможливі.
        """
        try:
            con = duckdb.connect(self.db_path, read_only=True)
            df = con.execute(self.SNAPSHOT_QUERY).fetchdf()

            if df.empty:
                logger.warning("⚠️ Feature Snapshot пропущено: датасет порожній")
                return ""

            digest = self._content_hash(df)
            file_path = STORE_DIR / f"features_h_{digest[:16]}.parquet"

            if file_path.exists():
                # Антикрихкість: дані не змінились -> не марнуємо місце і не
                # ламаємо історію версій дублікатом.
                logger.info(
                    f"📦 Feature Snapshot: дані не змінились "
                    f"(h={digest[:16]}), наявний {file_path.name} не чіпаємо"
                )
                return str(file_path)

            # Запис ЧЕРЕЗ COPY, а не `df.to_parquet()`: pyarrow у залежностях
            # відсутній (етап 23), тож `to_parquet` впав би з
            # ImportError саме тоді, коли дані вже змінились.
            con.execute(
                f"COPY ({self.SNAPSHOT_QUERY}) TO '{file_path}' (FORMAT PARQUET)"
            )
            logger.info(f"📦 Feature Snapshot створено: {file_path.name} (h={digest[:16]})")
            return str(file_path)
        except Exception as e:
            logger.error(f"Помилка створення Feature Snapshot: {e}")
            return ""
        finally:
            if 'con' in locals(): con.close()

    def get_training_data(self, limit: int = None) -> pd.DataFrame:
        """Отримує фічі для навчання та автоматично перевіряє їх на деградацію."""
        try:
            con = duckdb.connect(self.db_path, read_only=True)
            # Список онак — з єдиного джерела правди config/features.py,
            # щоб навчання і зчитування ніколи не розійшлися (етап 4 PLAN_64)
            feature_cols = ", ".join(
                [f"f.{c}" for c in DB_FEATURE_COLUMNS]
                + [f"p.{c}" for c in PROJECT_FEATURE_COLUMNS]
            )
            # `hackathon_id` — НЕ ознака, а ключ для ГРУПУВАННЯ при
            # розбитті (етап 32 PLAN_64): проєкти одного хакатону не мають
            # потрапити в train і test одночасно, бо ознаки хакатону
            # (prize_numeric, competition_density, organizer_reputation)
            # для них СПІЛЬНІ — інакше модель «пам'ятає» хакатон і метрика
            # завищується. Споживачі мають виключати його з ознак явно.
            query = f"""
                SELECT
                    {feature_cols},
                    p.{FEATURE_TARGET}, p.scraped_at, p.hackathon_id
                FROM features f
                JOIN projects p ON f.project_id = p.id
                WHERE p.description IS NOT NULL AND length(p.description) > 10
                ORDER BY p.scraped_at DESC
            """
            
            if limit:
                query += f" LIMIT {limit}"
                
            # `fetchdf()`, а НЕ `fetch_arrow_table()`.
            #
            # Раніше тут стояло «КРИТИЧНИЙ ФІКС: fetch_arrow_table() (нульове
            # копіювання)», але `pyarrow` НЕМАЄ в жодному файлі залежностей
            # (виміряно: requirements.txt, requirements.lock.txt, pyproject.toml)
            # і не встановлено — тож `get_training_data()` падав з
            # `ModuleNotFoundError` при **кожному** виклику. Тобто головний шлях
            # завантаження навчальних даних був неробочим.
            #
            # Його ховав мок: тест підміняв `fetch_arrow_table`, тому зелений
            # прогін нічого не говорив про реальний стан. Решта кодової бази
            # (10 місць) використовує `fetchdf()` — робимо так само: нова
            # залежність заради мікрооптимізації на 3296 рядках не варта.
            df = con.execute(query).fetchdf()
            
            self._monitor_data_quality(df)
            return df
        finally:
            if 'con' in locals(): con.close()

    def _monitor_data_quality(self, df: pd.DataFrame):
        """Feature Monitoring: перевіряє аномалії (Data Drift або збої скраперів)."""
        alerts = []
        
        # Перевірка 1: Чи не зламався скрапер GitHub?
        if df['has_github'].mean() < 0.05:
            alerts.append("Data Quality Alert: Понад 95% проектів не мають GitHub. Можливо змінилася верстка Devpost!")
            
        # Перевірка 2: Чи заповнюються семантичні фічі?
        if df['semantic_pca_1'].var() == 0:
            alerts.append("Data Quality Alert: Нульова дисперсія в semantic_pca_1 (LSA не працює)!")
            
        # Перевірка 3: Чи не зламався скрапер спонсорів?
        if df['uses_sponsor_tech'].mean() == 0.0:
            alerts.append("Data Quality Alert: Жоден проект не використовує технології спонсорів. Перевірте backfill_sponsors!")

        for alert in alerts:
            logger.warning(alert)
            if sentry_sdk:
                sentry_sdk.capture_message(alert, level="warning")

if __name__ == "__main__":
    print("=== ТЕСТУВАННЯ FEATURE STORE (Етап 11) ===")
    fs = LightweightFeatureStore()
    
    snapshot_path = fs.snapshot_features()
    print(f"✅ Зліпок створено за адресою: {snapshot_path}")
    
    df = fs.get_training_data()
    print(f"✅ Успішно зчитано {len(df)} записів.")
    print("✅ Моніторинг якості даних виконано.")
