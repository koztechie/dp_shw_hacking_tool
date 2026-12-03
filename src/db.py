from pathlib import Path
from datetime import datetime

import duckdb

# Гарантуємо правильні шляхи імпорту

from config.settings import SETTINGS  # noqa: E402
from src.logger import logger  # noqa: E402

import shutil
import threading

DB_PATH = Path(SETTINGS.db_path)
WAL_PATH = DB_PATH.with_suffix(".duckdb.wal")

def _recover_wal_if_needed():
    """Видаляє пошкоджений WAL і робить checkpoint перед першим з'єднанням."""
    if not WAL_PATH.exists():
        return

    try:
        # Спробувати відкрити — якщо WAL пошкоджений, буде помилка
        con = duckdb.connect(str(DB_PATH))
        con.execute("CHECKPOINT")  # Примусово злити WAL у основний файл
        con.close()
        logger.info("✅ WAL успішно checkpoint'нуто")
    except Exception as e:
        # КОНФЛІКТ ЛОКУ ≠ ПОШКОДЖЕННЯ WAL (етап 23 PLAN_64).
        #
        # Раніше будь-яка помилка вважалась «WAL пошкоджений», і код робив
        # `shutil.move(WAL -> .wal.corrupt)` — тобто ВІДКЛАВАВ файл у той
        # момент, коли його писав ІНШИЙ живий процес. Перевірено на практику
        # 2026-12-01: під час ретро-скрапінгу другий екземпляр скрипта
        # перейменував WAL працюючого письменника (FD лишився цілим завдяки
        # POSIX-rename, але майбутні відкриття вже не бачили б цього WAL,
        # якби письменник завершився аварійно).
        #
        # Тепер: якщо причина — чужий лок, НІЧОГО не чіпаємо і не піднімаємо
        # виключення: базою володіє інший процес, його WAL законний.
        if "Could not set lock" in str(e) or "Conflicting lock" in str(e):
            logger.info("🔒 БД зайнята іншим процесом — WAL не чіпаємо (це не пошкодження)")
            return

        logger.warning(f"⚠️ WAL пошкоджений ({e}). Видаляю та відновлюю...")
        # Backup пошкодженого WAL для діагностики
        backup = WAL_PATH.with_suffix(".wal.corrupt")
        shutil.move(str(WAL_PATH), str(backup))
        # Відкрити без WAL — DuckDB автоматично проігнорує відсутній WAL
        try:
            con = duckdb.connect(str(DB_PATH))
            con.execute("CHECKPOINT")
            con.close()
            logger.info("✅ БД відновлено без WAL (дані збережено)")
        except Exception as e2:
            logger.critical(f"❌ БД невідновна: {e2}")
            raise

# Викликати ОДИН РАЗ при імпорті модуля, до DuckDBPool
_recover_wal_if_needed()


class DuckDBPool:
    _read_con = None
    _write_con = None
    write_lock = threading.Lock()

    @classmethod
    def shutdown(cls):
        """Безпечне завершення: checkpoint + close."""
        try:
            if cls._write_con:
                cls._write_con.execute("CHECKPOINT")
                cls._write_con.close()
                cls._write_con = None
            
            if getattr(cls, "_read_con", None):
                cls._read_con.close()
                cls._read_con = None
                
            if hasattr(cls, "_read_cons"):
                for con in cls._read_cons:
                    con.close()
                cls._read_cons.clear()
        except Exception:
            pass  # Best-effort при shutdown

    @classmethod
    def get_read_connection(cls):
        if cls._read_con is None:
            cls._read_con = duckdb.connect(SETTINGS.db_path, read_only=True)
            cls._read_con.execute("PRAGMA enable_progress_bar=false")
            cls._read_con.execute("PRAGMA memory_limit='512MB'")
            cls._read_con.execute("PRAGMA threads=2")
        return cls._read_con

    @classmethod
    def get_write_connection(cls):
        if cls._write_con is None:
            Path(SETTINGS.db_path).parent.mkdir(parents=True, exist_ok=True)
            temp_dir = Path("./data/tmp")
            temp_dir.mkdir(parents=True, exist_ok=True)
            cls._write_con = duckdb.connect(SETTINGS.db_path, read_only=False)
            cls._write_con.execute("PRAGMA enable_progress_bar=false")
            cls._write_con.execute("PRAGMA memory_limit='512MB'")
            cls._write_con.execute("PRAGMA threads=2")
            cls._write_con.execute(f"PRAGMA temp_directory='{temp_dir}'")
        return cls._write_con

class PooledConnection:
    """Огортка для безпечної роботи з глобальним з'єднанням (ігнорує close)."""
    def __init__(self, read_only=False):
        self.read_only = read_only
        # Якщо read_only=True, беремо read-con, інакше write-con
        try:
            self.con = DuckDBPool.get_read_connection() if read_only else DuckDBPool.get_write_connection()
        except duckdb.Error:
            # DuckDB не дозволяє write_con та read_con одночасно в одному процесі у новіших версіях
            # через конфлікти конфігурацій. Якщо падає - використовуємо write-con для всього.
            self.con = DuckDBPool.get_write_connection()

    def __eq__(self, other):
        """Прозоре порівняння для тестів: PooledConnection(mock) == mock."""
        if isinstance(other, PooledConnection):
            return self.con == other.con
        return self.con == other

    def __hash__(self):
        return hash(self.con)

    def __getattr__(self, name):
        """Прозорий проксі до внутрішнього з'єднання."""
        return getattr(self.con, name)
            
    def execute(self, *args, **kwargs):
        if not self.read_only:
            with DuckDBPool.write_lock:
                return self.con.execute(*args, **kwargs)
        return self.con.execute(*args, **kwargs)

    def fetchdf(self):
        return self.con.fetchdf()

    def fetch_arrow_table(self):
        return self.con.fetch_arrow_table()

    def fetchone(self):
        return self.con.fetchone()
        
    def fetchall(self):
        return self.con.fetchall()

    def commit(self):
        if not self.read_only:
            with DuckDBPool.write_lock:
                return self.con.commit()

    def close(self):
        # Ми не закриваємо глобальне з'єднання
        pass

def get_connection(retries: int = 5, delay: float = 1.0, read_only: bool = False):
    """
    Повертає віртуальне з'єднання з пулу.
    Параметри retries і delay ігноруються, оскільки з'єднання завжди відкрите.
    """
    return PooledConnection(read_only=read_only)

def backup_db():
    """Створює timestamped backup."""
    backup_dir = Path(SETTINGS.db_path).parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Export requires an empty directory or specific file, DuckDB EXPORT DATABASE creates a folder
    # with the schema and parquet files inside.
    backup_path = backup_dir / f"dp_shw_backup_{timestamp}"
    backup_path.mkdir(exist_ok=True)
    con = get_connection()
    try:
        con.execute(f"EXPORT DATABASE '{backup_path}' (FORMAT PARQUET)")
        logger.info(f"Бекап успішно створено у директорії: {backup_path}")
    except Exception as e:
        logger.error(f"Помилка створення бекапу: {e}")
    finally:
        con.close()


# ⚠️ КОНТРАКТ ДАНИХ: семантика кожної колонки (типи, NULL-допуски, робоча
# дефініція «переможець», класифікація prize_track) описана в
# **docs/DATA_CONTRACT.md**. Змінюєш DDL нижче — оновлюй контракт тим самим
# комітом: tests/unit/test_data_contract.py звіряє колонки цих таблиць із
# документом і падає, якщо вони розійшлися (етап 17 PLAN_64).
MIGRATIONS = [
    # v0: Initial schema
    """
    CREATE TABLE IF NOT EXISTS hackathons (
        id VARCHAR PRIMARY KEY,
        url VARCHAR,
        title VARCHAR,
        organizer VARCHAR,
        start_date VARCHAR,
        end_date VARCHAR,
        prize_total VARCHAR,
        participant_count INTEGER,
        themes VARCHAR,
        sponsors VARCHAR,
        judging_criteria VARCHAR,
        judges_info VARCHAR,
        scraped_at TIMESTAMP DEFAULT current_timestamp
    );
    CREATE TABLE IF NOT EXISTS projects (
        id VARCHAR PRIMARY KEY,
        hackathon_id VARCHAR NOT NULL,
        title VARCHAR,
        description VARCHAR,
        tech_tags VARCHAR,
        team_size INTEGER,
        likes INTEGER,
        github_url VARCHAR,
        demo_url VARCHAR,
        is_winner BOOLEAN DEFAULT FALSE,
        prize_track VARCHAR,
        win_score FLOAT,
        readme_length INTEGER,
        commit_count_48h INTEGER,
        project_url VARCHAR,
        scraped_at TIMESTAMP DEFAULT current_timestamp
        -- FOREIGN KEY (hackathon_id) REFERENCES hackathons(id) прибрано (етап 5 PLAN_64):
        -- у DuckDB 1.5.x FK робить таблицю-батька НЕВИДАЛЮВАНОЮ (DELETE/TRUNCATE
        -- падає з внутрішньою помилкою і валить з'єднання, а DROP блокується
        -- застарілим записом каталогу). Цілісність забезпечує застосунок:
        -- скрапер додає хакатон перед проєктом, feature_store — перед ознаками,
        -- а інтегральність перевіряють тести (tests/integrity, етап 26).
    );
    CREATE TABLE IF NOT EXISTS features (
        project_id VARCHAR PRIMARY KEY,
        uses_sponsor_tech BOOLEAN,
        tech_count INTEGER,
        has_social_angle BOOLEAN,
        description_length INTEGER,
        novelty_score FLOAT,
        has_github BOOLEAN,
        readme_length INTEGER,
        commit_count_48h INTEGER,
        final_score FLOAT,
        sponsor_challenge_match BOOLEAN,
        has_video_demo BOOLEAN,
        competition_density FLOAT,
        prize_numeric INTEGER,
        semantic_pca_1 FLOAT,
        semantic_pca_2 FLOAT,
        semantic_pca_3 FLOAT,
        github_stars INTEGER DEFAULT 0,
        repo_size INTEGER DEFAULT 0,
        repo_issues INTEGER DEFAULT 0,
        days_before_deadline INTEGER DEFAULT 0,
        prize_per_team FLOAT DEFAULT 0.0,
        organizer_reputation INTEGER DEFAULT 0
        -- FOREIGN KEY (project_id) REFERENCES projects(id) прибрано — див. коментар вище.
    );
    CREATE TABLE IF NOT EXISTS predictions (
        id VARCHAR PRIMARY KEY,
        hackathon_url VARCHAR,
        generated_at TIMESTAMP DEFAULT current_timestamp,
        idea_1_title VARCHAR,
        idea_1_description VARCHAR,
        idea_1_score FLOAT,
        idea_2_title VARCHAR,
        idea_2_description VARCHAR,
        idea_2_score FLOAT,
        idea_3_title VARCHAR,
        idea_3_description VARCHAR,
        idea_3_score FLOAT,
        selected_idea INTEGER,
        techspec VARCHAR
    );
    CREATE TABLE IF NOT EXISTS feedback (
        prediction_id VARCHAR,
        won BOOLEAN,
        actual_place INTEGER,
        created_at TIMESTAMP DEFAULT current_timestamp
    );
    CREATE TABLE IF NOT EXISTS experiments (
        run_id VARCHAR PRIMARY KEY,
        timestamp TIMESTAMP DEFAULT current_timestamp,
        model_name VARCHAR,
        hyperparameters VARCHAR,
        metrics VARCHAR,
        model_path VARCHAR
    );
    CREATE SEQUENCE IF NOT EXISTS audit_log_id_seq START 1;
    CREATE TABLE IF NOT EXISTS audit_log (
        id INTEGER PRIMARY KEY DEFAULT nextval('audit_log_id_seq'),
        timestamp TIMESTAMP DEFAULT current_timestamp,
        user_ip VARCHAR,
        endpoint VARCHAR,
        method VARCHAR,
        status_code INTEGER,
        details VARCHAR
    );
    """,
    # v1: Add indexes and has_video (as suggested)
    """
    ALTER TABLE features ADD COLUMN IF NOT EXISTS has_video BOOLEAN;
    UPDATE features SET has_video = FALSE WHERE has_video IS NULL;
    -- Вторинні індекси `projects` ПРИБРАНО (міграція v6, етап 21 PLAN_64).
    -- У цій збірці DuckDB 1.5.6 оновлення колонки, що входить в індекс,
    -- падає з внутрішньою помилкою «Attempting to dereference an optional
    -- pointer that is not set» і **інвалідизує все з'єднання** (виміряно:
    -- `is_winner` / `scraped_at` / `hackathon_id` — крах, `title` / `likes` — ОК).
    -- А `ON CONFLICT DO UPDATE` зобов'язаний оновлювати `scraped_at` (етап 21),
    -- тому без зняття індексів ідемпотентний запис неможливий.
    -- На 2519 рядках вторинний індекс у DuckDB (колоночному) не дає виграшу —
    -- повний скан векторизований. Відкат: CREATE INDEX IF NOT EXISTS (див. v6).
    CREATE INDEX IF NOT EXISTS idx_features_project_id ON features(project_id);
    CREATE INDEX IF NOT EXISTS idx_predictions_hackathon_url ON predictions(hackathon_url);
    CREATE INDEX IF NOT EXISTS idx_feedback_prediction_id ON feedback(prediction_id);
    """,
    # v2: Спостережуваність ШІ (етап 15 PLAN_64).
    # Кожен рівень каскаду (mimo / openrouter / offline) пише рядок із
    # реальною латентністю, статусом і якістю JSON — без цього неможливо
    # сказати, чи «максимально точно» перед зміною промпту чи моделі.
    """
    CREATE SEQUENCE IF NOT EXISTS ai_calls_id_seq START 1;
    CREATE TABLE IF NOT EXISTS ai_calls (
        id INTEGER PRIMARY KEY DEFAULT nextval('ai_calls_id_seq'),
        ts TIMESTAMP DEFAULT current_timestamp,
        task VARCHAR,
        provider VARCHAR,
        model VARCHAR,
        status VARCHAR,
        latency_ms INTEGER,
        tokens_in INTEGER,
        tokens_out INTEGER,
        schema_ok BOOLEAN,
        first_pass BOOLEAN,
        error VARCHAR
    );
    CREATE INDEX IF NOT EXISTS idx_ai_calls_ts ON ai_calls(ts);
    CREATE INDEX IF NOT EXISTS idx_ai_calls_provider ON ai_calls(provider);
    """,
    # v3: Прапорець якості парсингу дат (етап 18 PLAN_64).
    # NULL  = ще не оцінювали (наявні історичні рядки до ретро-скрапингу, етап 23)
    # FALSE = рядок дат був, але ми його НЕ зрозуміли (сигнал для якості даних)
    # TRUE  = формат розпізнано (включно з "Ongoing" і порожнім полем)
    # Деталі: docs/DATA_CONTRACT.md, розділ «Таблиця hackathons».
    """
    ALTER TABLE hackathons ADD COLUMN IF NOT EXISTS date_parse_ok BOOLEAN;
    """,
    # v4: Числовий призовий фонд і чесні NULL (етап 19 PLAN_64, факт F7).
    # prize_total лишається raw-текстом (для показу), число і валюта — окремо.
    # Дані: 'Unknown' -> NULL, а історичне participant_count=0 -> NULL, бо 0
    # означав «даних немає», а не «нуль учасників» (невідомо ≠ нуль).
    """
    ALTER TABLE hackathons ADD COLUMN IF NOT EXISTS prize_amount DOUBLE;
    ALTER TABLE hackathons ADD COLUMN IF NOT EXISTS prize_currency VARCHAR;
    UPDATE hackathons SET prize_total = NULL WHERE prize_total = 'Unknown';
    UPDATE hackathons SET participant_count = NULL WHERE participant_count = 0;
    """,
    # v5: Аудит міток — `projects.award_type` (етап 20 PLAN_64, факт F8).
    # `is_winner = (prize_track IS NOT NULL)` робив «переможцем» будь-який бейдж,
    # тому серед 148 «переможців» було 66 відзнак за участь (44.6% шуму).
    # Правило і семантика — docs/DATA_CONTRACT.md §3; обчислення —
    # src/analyzer/award_classifier.py (єдине джерело правди, не SQL).
    # Тут ЛИШЕ колонка: значення заповнює backfill_award_types() з init_db,
    # щоб правило не довелося дублювати в SQL і в Python.
    # Значення: grand | track | participation | none.
    """
    ALTER TABLE projects ADD COLUMN IF NOT EXISTS award_type VARCHAR;
    """,
    # v6: Зняття вторинних індексів `projects` (етап 21 PLAN_64).
    # Чому: оновлення індексованої колонки падає в DuckDB 1.5.6 (див.
    # коментар у v0), а ідемпотентний запис (`ON CONFLICT DO UPDATE`) зобов'язаний
    # оновлювати `scraped_at`. Без цього етап 21 просто не реалізується.
    # Це ЄДИНЕ відхилення від «відкат = міграція без зміни схеми»: змінюється
    # лише набір індексів, не колонок. Відкат — так само міграція:
    #   CREATE INDEX IF NOT EXISTS idx_projects_hackathon_id ON projects(hackathon_id);
    #   CREATE INDEX IF NOT EXISTS idx_projects_is_winner ON projects(is_winner);
    #   CREATE INDEX IF NOT EXISTS idx_projects_scraped_at ON projects(scraped_at);
    # (ідемпотентні; на 2519 рядках вони не дають вимірюваного виграшу).
    """
    DROP INDEX IF EXISTS idx_projects_hackathon_id;
    DROP INDEX IF EXISTS idx_projects_is_winner;
    DROP INDEX IF EXISTS idx_projects_scraped_at;
    """,
    # v7: Якість GitHub-даних (етап 24 PLAN_64).
    #
    # Правило — «відсутнє ≠ нуль» (те саме, що для цін в етапі 19): `0` для
    # `readme_length` означає «README порожній», а НЕ «не знято через ліміт».
    # Раніше невдача (403/404/ліміт) давала нулі, і в ознаку потрапляла
    # хибна «нульова якість».
    #
    # Тому наявні 0 -> NULL + причина; реальні значення дасть перерахунок
    # (крок ③ етапа) з увімкненим GITHUB_TOKEN. `github_stars`/`repo_size`/
    # `repo_issues` — НОВІ колонки: раніше вони взагалі не зберігались
    # (скрапер їх рахував і викидав), тож у `features` були постійними нулями.
    #
    # `DEFAULT 0` на цих колонках лишається (DuckDB не дає зняти його через
    # ALTER) — але єдиний запис у `features` робить `batch_features` і він
    # передає значення явно, тому випадкового 0 не буде.
    """
    ALTER TABLE projects ADD COLUMN IF NOT EXISTS github_stars INTEGER;
    ALTER TABLE projects ADD COLUMN IF NOT EXISTS repo_size INTEGER;
    ALTER TABLE projects ADD COLUMN IF NOT EXISTS repo_issues INTEGER;
    ALTER TABLE projects ADD COLUMN IF NOT EXISTS github_null_reason VARCHAR;
    ALTER TABLE features ADD COLUMN IF NOT EXISTS github_metrics_available BOOLEAN DEFAULT FALSE;

    UPDATE projects SET readme_length = NULL WHERE readme_length = 0;
    UPDATE projects SET commit_count_48h = NULL WHERE commit_count_48h = 0;
    UPDATE projects SET github_null_reason = 'not_fetched'
     WHERE readme_length IS NULL AND commit_count_48h IS NULL;
    UPDATE projects SET github_null_reason = 'no_url'
     WHERE github_url IS NULL OR github_url = '';

    UPDATE features SET readme_length = NULL, commit_count_48h = NULL,
           github_stars = NULL, repo_size = NULL, repo_issues = NULL;
    UPDATE features SET github_metrics_available = FALSE;
    """,
    # v8: Гіпотеза тренування (етап 36 PLAN_64).
    #
    # Коже тренування має писати рядок «гіпотеза / результат». Раніше в
    # `experiments` були лише `hyperparameters` (параметри) і `metrics`
    # (числа) — але ГІПОТЕЗА це інше питання: «ЩО я намагався довести?»
    # (напр. «SMOTE+XGBoost б'є baseline»). Без неї історія експериментів
    # стає просто набором чисел, і неможливо відповісти «чи справдилась
    # гіпотеза» — тобто замикається цикл навчання (етап 36).
    #
    # `IF NOT EXISTS` — ідемпотентно (як і решта міграцій після v0).
    """
    ALTER TABLE experiments ADD COLUMN IF NOT EXISTS hypothesis VARCHAR;
    """,
]

def reset_training_tables(con) -> dict:
    """Очищує навчальні таблиці й повертає кількість видалених рядків (етап 5 PLAN_64).

    ЧОМУ `CREATE OR REPLACE`, А НЕ `DELETE`: у DuckDB 1.5.6 будь-який
    DELETE/TRUNCATE з таблиці, на яку посилається FOREIGN KEY, падає з
    внутрішньою помилкою «Attempting to dereference an optional pointer that is
    not set» і **валить усе з'єднання** (перевірено на реальній базі).
    `CREATE OR REPLACE` проходить повз цей шлях і відновлює таблицю з повною
    схемою (PRIMARY KEY, NOT NULL, DEFAULT, FOREIGN KEY) з того самого DDL,
    що й init_db — джерело правди одне: MIGRATIONS.

    Таблиці без FK (predictions, feedback) чистяться звичайним DELETE.

    ВАЖЛИВО (етап 20): після перебудови застосовуються ВСІ міграції після v0,
    а не лише v1. `CREATE OR REPLACE` відкочує таблицю до стану v0, тож колонки
    з v3/v4/v5 (`date_parse_ok`, `prize_amount`, `prize_currency`, `award_type`)
    зникали б після кожного скидання — втрата колонок без жодного
    застереження. Усі міграції після v0 ідемпотентні (IF NOT EXISTS /
    UPDATE ... WHERE), тому повторне застосування безпечне.
    """
    counts: dict = {}
    ddl_v0 = MIGRATIONS[0]

    # 1) Таблиці, що мають FK-дочірні залежності: перебудова порожніх
    for name in ("features", "projects", "hackathons"):
        stmt = _extract_create_table(ddl_v0, name)
        if not stmt:
            logger.error(f"DDL для таблиці {name} не знайдено — пропущено")
            continue
        counts[name] = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        replace_stmt = stmt.replace("CREATE TABLE IF NOT EXISTS", "CREATE OR REPLACE TABLE", 1)
        con.execute(replace_stmt)

    # 2) Таблиці без FK: звичайне видалення рядків
    for name in ("predictions", "feedback"):
        counts[name] = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        con.execute(f"DELETE FROM {name}")

    # 3) Повторне застосування v1..vN (ALTER ... IF NOT EXISTS / CREATE INDEX
    # IF NOT EXISTS) — відновлює колонки v3/v4/v5, `has_video` та індекси,
    # знищені разом із таблицями.
    for migration in MIGRATIONS[1:]:
        con.execute(migration)

    logger.info(f"🧹 Навчальні таблиці очищено: {counts}")
    return counts


def _extract_create_table(ddl: str, table_name: str) -> str:
    """Витягує один `CREATE TABLE IF NOT EXISTS <name> (...)` з тексту DDL."""
    prefix = ["CREATE", "TABLE", "IF", "NOT", "EXISTS"]
    for stmt in ddl.split(";"):
        stmt = stmt.strip()
        if not stmt:
            continue
        parts = stmt.split()
        if len(parts) > len(prefix) and parts[:len(prefix)] == prefix and parts[len(prefix)] == table_name:
            return stmt
    return ""


def init_db():
    """
    Ініціалізує всі таблиці бази даних DuckDB та застосовує міграції.

    Семантика колонок `hackathons`/`projects`/`features` — у
    docs/DATA_CONTRACT.md (контракт синхронізується тестом
    tests/unit/test_data_contract.py; етап 17 PLAN_64).
    """
    from src.utils import backup_database

    backup_database(SETTINGS.db_path)

    con = get_connection()
    try:
        con.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)")
        
        # Отримуємо поточну версію (якщо таблиця порожня, то -1, щоб застосувати v0)
        current_res = con.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
        current = current_res if current_res is not None else -1
        
        for i, migration in enumerate(MIGRATIONS):
            if i > current:
                logger.info(f"Застосування міграції v{i}...")
                con.execute(migration)
                con.execute("INSERT INTO schema_version VALUES (?)", [i])
                con.commit()

        # Перевірка інваріантів ключів URL (етап 21 PLAN_64): `id` = uuid5(url),
        # тож без нормалізації «той самий» хакатон у двох написаннях (http/https,
        # завершальний слеш, utm_*) дав би два рядки. Тут ЛИШЕ перевірка —
        # виправлення на місці неможливе (баг DuckDB 1.5.6: DELETE/UPDATE PK),
        # деталі й відомий спосіб відновлення — у `verify_url_keys`.
        from src.scraper.url_normalizer import verify_url_keys

        url_check = verify_url_keys(con)
        if all(v["ok"] for v in url_check.values()):
            logger.info(
                "🔗 URL-ключі OK: "
                + ", ".join(
                    f"{t} {v['rows']} рядків, 0 неканонічних/дублікатів"
                    for t, v in url_check.items()
                )
            )

        # Бекфіл `award_type` після міграцій (етап 20 PLAN_64): правило живе
        # в Python (award_classifier), не в SQL — інакше довелося б дублювати.
        # Виконується лише для NULL, тому на порожній/свіжій базі це no-op,
        # а відновлена з бекапу база отримує 100% покриття міток.
        from src.analyzer.award_classifier import backfill_award_types

        filled = backfill_award_types(con)
        if filled:
            con.commit()
            logger.info(f"🏷️ award_type заповнено для {filled} проектів.")
                
        # Міграція для існуючої таблиці, що була створена без DEFAULT
        try:
            con.execute("UPDATE audit_log SET id = nextval('audit_log_id_seq') WHERE id IS NULL")
            con.execute("CHECKPOINT")
        except Exception:
            pass

        logger.info("База даних DuckDB успішно ініціалізована та перевірена.")
    finally:
        con.close()


if __name__ == "__main__":
    init_db()
