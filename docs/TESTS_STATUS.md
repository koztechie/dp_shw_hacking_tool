# TESTS_STATUS — звіт стану тестів

**Дата:** 2026-11-30 · **Оновлено:** 2026-12-01 (після етапів 10–12 `PLAN_64.md`) · **Коміт:** див. `git log`
Середовище: Python 3.12.16, `requirements.lock.txt` (106 пакетів).
Це виміряна база для наступних етапів (13–16): без неї «покращення» неможливо довести.

> **Оновлення 2026-12-01 (етап 12):** 272 → **347 тестів** (+22 парсер дат, +13 парсер хакатонів, +11 scorer, +8 pipeline, +18 routes_ml, +3 feature_store); покриття 67.90% → **75.90%**, гейт `--cov-fail-under` 65 → **74** (правило: рухається лише вгору). Чотири критичні модулі: `hackathon_parser` 13.1→**95.2%**, `scorer` 17.8→**91.1%**, `routes_ml` 35.8→**75.5%**, `pipeline` 21.5→**96.2%**.

---

## 1. Підсумок прогонів

| # | Команда | Результат | Час |
|---|---|---|---|
| ① | `venv/bin/python -m pytest -q -o addopts="" -p no:cacheprovider --timeout=120` (без `-x`, без покриття) | **347 зібрано · 347 пройшло · 0 впало** | ~55 c |
| ② | `venv/bin/python -m pytest -p no:cacheprovider` (штатні `addopts`: `--cov=src`, `--cov-fail-under=74`, `timeout=60`) | **347 passed**, покриття **75.90%** (гейт 74 пройдено), exit **0** | ~95 c |

**Падіння в поточному прогоні: 0** (доказ — обидві команди вище, exit-коди 0).
**Додатково:** два послідовні повні прогони зі скроном `find data -type f` → **0 змін** у `data/` (етапи 10–12).

## 2. Склад набору (347)

| Каталог | Тестів | Найбільші файли |
|---|---|---|
| `tests/unit/` | 273 | `test_coverage_boost.py` 30, `test_url_validation.py` 23, **`test_period_parser.py` 22** (етап 12), `test_scraper.py` 19, `test_hackathon_parser.py` 13, `test_scorer.py` 11 |
| `tests/integration/` | 73 | `test_csrf_protection.py` 29, `test_api_endpoints.py` 18, **`test_routes_ml_pages.py` 18** (етап 12), `test_backup_restore.py` 4, `test_chaos.py` 4 |
| `tests/e2e/` | 1 | `test_full_workflow.py` (розширення — етап 49) |
| `tests/performance/` | 0 | файлів тестів немає |

## 3. Відомі падіння (з конкретними nodeid)

### 3.1 У поточному прогоні — немає

### 3.2 Знайдено й виправлено в цій сесії

| nodeid | Причина | Стадія виправлення |
|---|---|---|
| `tests/unit/test_backup_restore.py::TestBackupRestore::test_backup_database_success` | регрес **свого етапу 5**: `db_backup` почав брати каталог від `DB_PATH`, а тест чекав `PROJECT_ROOT` | етап 7 (переписано на реальні шляхи в `tmp_path`) |
| `tests/integration/test_api_endpoints.py::TestCSRFProtection::test_csrf_blocks_external_origin` | мій етап 7 спершу зробив повний CSRF-пропуск у тестовому режимі, зламавши чинний контракт | етап 7 (вимкнено лише шар токена, шар походження лишився) |
| `tests/integration/test_chaos.py::TestChaosEngineering::test_scraper_network_failure[asyncio]` | **застарілий ключ** у `.pytest_cache`: суфікса `[asyncio]` у збірці більше немає, сам тест існує і **проходить** | потребує `pytest --cache-clear` (етап 11) |
| `tests/unit/test_predictor.py::TestPredictor::test_verify_model_integrity_missing_checksum` | **застарілий ключ**: тесту не існує (належав видаленому `tests/test_predictor.py`); зараз є `..._missing_signature` — він проходить | потребує `pytest --cache-clear` (етап 11) |

> Обидва останні — не падіння, а **бруд кешу**: `.pytest_cache/v/cache/lastfailed` містить nodeid, яких уже нема в збірці, тому pytest не може їх очистити.

## 4. Покриття: 67.58% (2881/4263 інструкцій, 1382 пропущено)

### 12 найслабших файлів

| Покриття | Файл | Стосується |
|---|---|---|
| **13.1%** | `src/analyzer/hackathon_parser.py` | F6 — парсер дат (етап 18) |
| **17.8%** | `src/analyzer/scorer.py` | точність скорингу (етап 12) |
| **19.8%** | `src/analyzer/xai_explainer.py` | пояснення прогнозу (опц. `shap`) |
| **21.5%** | `src/analyzer/pipeline.py` | основний конвеєр аналізу |
| **22.4%** | `src/analyzer/rate_limiter.py` | ліміти ШІ |
| 26.5% | `src/analyzer/organizer_osint.py` | OSINT організатора |
| 27.0% | `src/analyzer/rules_extractor.py` | витяг hard constraints |
| 35.5% | `src/api/routes_ml.py` | ендпоінти ідей/ТЗ |
| 37.1% | `src/api/routes_training.py` | навчання + скидання |
| 42.3% | `src/ml/embedder.py` | семантичні ознаки |
| 50.5% | `src/ml/predictor.py` | **F10 — завантаження моделі** |
| 53.3% | `src/analyzer/prompt_manager.py` | промпти (етап 44) |

Найкраще серед великих: `hackathon_selector.py` 88.1%, **`middleware.py` 85.7%** (CSRF, етап 7), `routes_analyze.py` 72.6%, `ai_client.py` 72.3%, `train_ensemble.py` 72.3%.

## 5. Порожні тест-файли (F19) — ✅ вирішено етапом 11

Станом на 2026-12-01 **порожніх тест-файлів немає (0)**:

* **написано:** `tests/unit/test_url_validation.py` (23 тести SSRF, зокрема DNS-rebinding), `tests/integration/test_backup_restore.py` (4 справжні тести бекапу);
* **видалено:** `tests/unit/test_db_operations.py`, `tests/integration/test_ml_pipeline.py`, `tests/performance/test_load_limits.py`;
* додано `--ignore=tests/debug` у `addopts` і CI-гард «≥ 225 тестів».

## 6. Зв'язок із фактами F10–F22

| Факт | Статус тестів сьогодні |
|---|---|
| F10 (модель-заглушка 31 байт) | тести `test_predictor.py` **проходять**, бо працюють з моками — вони **не ловлять** виробничий заглушка; гард з'явиться на етапі 27 (`verify_models.py`) |
| F12 (метрики від моків у `metrics_history`) | `test_ml_pipeline.py::test_train_xgboost_success` проходить навмисно з моками; етап 10 відокремить їх від реального `data/models/` |
| F13 (хардкод метрик дашборда) | тестів на відсутність хардкоду немає — додається етапом 33 |
| F16 (`pages=` у планувальниках) | зараз `--dry-run` обох скриптів проходить; автоматичного тесту немає — етап 13 |
| F19 (порожні файли) | див. §5 — етап 11 |
| F21 (OpenRouter вимкнено) | `ai_client`-тести проходять з моками; рівень не перевіряється по-справжньому — етап 40 |
| F22 (бруд кешу, `tests/debug/*`) | `test_perfect_prediction.py` перейменовано (етап 2); **`lastfailed` досі брудний** — етап 11 |

## 7. Наступні кроки (етапи 12–16)

1. ~~**Етап 10:** тести не пишуть у `data/models`~~ ✅ (2026-11-30): шлях артефактів → `SETTINGS.models_dir`, `find data -type f` → 0 змін.
2. ~~**Етап 11:** порожні файли, кеш, `tests/debug`~~ ✅ (2026-12-01): 5 файлів вирішено, `--ignore=tests/debug`, CI-гард ≥ 225.
3. **Етап 12:** підняти покриття критичних для точності шляхів (`hackathon_parser` 13%, `scorer` 18%, `pipeline` 22%) і зафіксувати гейт = поточне − 1.
4. **Етап 13:** CI — розділення unit/integration, перевірка шляхів (`grep "mavi-step"`), скан секретів.
5. **Етапи 14–16:** `scripts/check.sh`, метрики ШІ-викликів (`ai_calls`), ротація логів.

**Не робити:** піднімати `--cov-fail-under` заради цифр — поріг рухається лише після фактичного росту покриття.
