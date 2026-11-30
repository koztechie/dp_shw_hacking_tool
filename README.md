# ⚡ DP_SHW Hacking Tool

Локальна MLOps-система для аналізу хакатонів Devpost: збір даних → ML-скоринг → генерація ідей → технічне завдання (TechSpec) з експортом у Markdown.

> **Статус на 2026-11-30:** див. **[`docs/STATUS.md`](docs/STATUS.md)** — що працює, що ні і які цифри виміряно насправді. План доведення — **[`docs/PLAN_64.md`](docs/PLAN_64.md)** (64 етапи).

## 🚀 Швидкий старт

### 1. Налаштування оточення
Скопіюйте шаблон і заповніть секрети (одне джерело правди — `.env.example`):
```bash
cp .env.example .env
openssl rand -hex 32   # для MODEL_SIGN_KEY, CSRF_SECRET, API_SECRET_KEY
```
Обов'язкові: `MODEL_SIGN_KEY`, `CSRF_SECRET`, `API_SECRET_KEY` (≥32 символів).
Опційні ШІ-ключі: `MIMO_API_KEY`, `OPENROUTER_API_KEY` — **порожній ключ означає, що рівень каскаду вимкнено**, а не «все працює».
Повний перелік змінних — у `.env.example`; `./scripts/check_env.sh` перевіряє, що шаблон і `config/settings.py` збігаються (гард: `tests/unit/test_env_template.py`).

### 2. Запуск системи
```bash
./start.sh
```
Відкрийте у браузері: **http://127.0.0.1:8000**. `start.sh` перевіряє `venv`, за потреби ставить залежності з `requirements.lock.txt` і запускає uvicorn (джерело правди запуску — один файл).

---

## ⚙️ Робочий процес (Workflow)

1. **Навчання (Training):** `/training` → фоновий збір хакатонів, проєктів, тегів і метрик GitHub у DuckDB (`src/api/routes_training.py`, `src/scraper/orchestrator.py`).
2. **Аналіз (Analyze):** `/analyze` → завантаження сторінки, витяг юридичних правил (Hard Constraints) і стратегічний ШІ-аналіз (`src/api/routes_analyze.py`, `src/analyzer/pipeline.py`). Запити фільтруються SSRF-гардом `is_safe_devpost_url` (тести: `tests/integration/test_api_endpoints.py`).
3. **Вибір ідеї (Ideas):** генерується 3 ідеї, кожна отримує бал від ML-моделі та ШІ-судді (`src/analyzer/scorer.py`, `src/ml/predictor.py`).
   > ⚠️ **Чесно:** модельний артефакт у `data/models/` зараз є тестовим заглушкою, тому відсоток перемоги не інтерпретується. Реальна виміряна якість і що для цього робиться — у `docs/STATUS.md`, етапи 27–36 `docs/PLAN_64.md`.
4. **TechSpec:** погодинний план на 48 годин + експорт у **Markdown** (`src/analyzer/techspec_pipeline.py`, `src/ui/templates/techspec.html`).

---

## 🧠 Каскад ШІ (реальний, як він є сьогодні)

Рівні вмикаються лише за наявністю конфігурації (`src/analyzer/ai_client.py::generate_json_with_failover`):

| Рівень | Джерело | Коли вмикається |
|---|---|---|
| 1 | Прямий MiMo API (`MIMO_API_KEY`, OpenAI-сумісний SDK) | ключ задано |
| 2 | OpenRouter (`OPENROUTER_API_KEY`) | ключ задано; **поки не заданий — рівень вимкнено** |
| 3 | Офлайн-заглушки | коли недоступні всі рівні |

Кожен перехід логується із причиною; захист: rate-limiter (`src/analyzer/rate_limiter.py`), circuit breaker і retry (`src/analyzer/ai_client.py`), обмеження розміру відповіді 100 KB, валідація JSON-схеми (`src/analyzer/prompt_validator.py`).
> Рівень через **OpenCode + MiMo-V2.6-Flash** додається етапом 40 `docs/PLAN_64.md` і буде доданий сюди одночасно з кодом.

## 🛡 Захист і цілісність

* **CSRF — два обов'язкові шари:** походження запиту (`Origin`/`Referer`) + HMAC-токен `HMAC(CSRF_SECRET, "local:<година>")`; браузер отримує його з `GET /api/csrf-token` і додає автоматично (`src/ui/static/js/app.js`). Гард: **29 тестів** `tests/integration/test_csrf_protection.py`.
* **Локальний доступ:** чутливі операції (`/training/start`, `/training/reset`, `/ml/retrain`, `/feedback`) вимагають `127.0.0.1` (`src/api/core.py::verify_local_access`).
* **Скидання даних:** `POST /training/reset` вимагає підтвердження `confirm=DELETE`, створює резервну копію **перед** видаленням і працює в одній транзакції (`src/api/routes_training.py`, `src/db.py::reset_training_tables`).
* **Резервні копії:** `src/db_backup.py` (каталог завжди поруч із БД) + `scripts/daily_backup.sh`, ротація 7 останніх (тести: `tests/unit/test_backup_restore.py`).
* **База:** DuckDB із транзакціями, `CHECKPOINT` і відновленням WAL (`src/db.py`).

## 🛠 Технологічний стек

**Backend:** Python 3.12 (`pyproject.toml`, CI `.github/workflows/tests.yml`), FastAPI, Uvicorn
**Data & ML:** DuckDB, Pandas, Scikit-Learn, XGBoost, Imbalanced-learn, Sentence-Transformers
**AI & Scraping:** `openai` SDK (OpenAI-сумісні ендпоїнти), httpx, BeautifulSoup4, lxml
**DevOps:** Loguru, Sentry, uv + `requirements.lock.txt`
**Frontend:** Jinja2, HTML5/CSS3/JS (Vanilla)

## 🧪 Перевірка перед змінами

```bash
./scripts/check_env.sh      # середовище, lock-файл, ШІ-конфігурація
python -m pytest tests -q   # 245 тестів (стан на 2026-11-30)
```

## 📄 Документація

* [`docs/STATUS.md`](docs/STATUS.md) — чесний статус: працює / не працює / виміряні цифри.
* [`docs/PLAN_64.md`](docs/PLAN_64.md) — 64-етапний план доведення з критеріями приймання.
* [`docs/VOICE.md`](docs/VOICE.md) — **джерело тону** для копірайту інтерфейсу (інтерфейсні рядки — `src/ui/i18n/uk.py`).
* [`.env.example`](.env.example) — повний перелік змінних середовища.
