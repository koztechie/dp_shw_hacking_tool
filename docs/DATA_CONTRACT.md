# DATA_CONTRACT — контракт даних DP_SHW

**Дата:** 2026-12-01 · **Джерело правди для схеми:** `src/db.py` → `MIGRATIONS`
**Покриття:** `hackathons`, `projects`, `features` (+ зв'язки з `predictions`, `feedback`)

## Навіщо цей документ

Контракт — це **одне місце, де визначена семантика колонок**. Без нього кожен
модуль вигадує власну (подвійна правда): парсер вважає `0` «немає даних», ML —
«нульова ознака», інтерфейс — «немає учасників». Правила:

1. **DDL і контракт синхронізовані автоматично:** `tests/unit/test_data_contract.py`
   парсить `MIGRATIONS` і вимагає, щоб кожна колонка трьох таблиць була
   описана тут (і навпаки). Змінив DDL — тест упав, поки не оновив контракт.
2. **NULL ≠ 0.** Відсутнє значення — це `NULL`. `0` означає «справжній нуль».
   Де в історичних даних це правило порушено — вказано нижче як відомий дефект.
3. **Типи — як у `MIGRATIONS`** (DuckDB). Зміна типу = зміна контракту.

---

## 1. Таблиця `hackathons` (16 колонок)

| Колонка | Тип | NULL дозволений? | Семантика / допуск |
|---|---|---|---|
| `id` | VARCHAR PK | **ні** | `uuid5(NAMESPACE_URL, url)` — стабільний ідентифікатор від URL |
| `url` | VARCHAR | **ні** | Повний URL сторінки хакатону на `devpost.com` |
| `title` | VARCHAR | **ні** | Назва; `'Unknown'` немає бути (парсер повертає лише реальну назву) |
| `organizer` | VARCHAR | так | Організатор з Devpost API (поле organization_name); може бути порожнім |
| `start_date` | VARCHAR | так | **ISO `YYYY-MM-DD`** або `NULL`. *Відомий дефект F6:* у наявних 87 рядках лежить сміття від зрізу рядка (`'Apr 05 - 0'`) — очікується ретро-скрапинг (етап 18). Парсер дат: `src/scraper/period_parser.py` (етап 12) |
| `end_date` | VARCHAR | так | Те саме; кінець періоду. Дозволений перехід року (`Dec 20 → Jan 05`) |
| `date_parse_ok` | BOOLEAN | так | **Якість парсингу дат (міграція `v3`, етап 18).** `NULL` — ще не оцінювали (історичні рядки до ретро-скрапингу); `FALSE` — рядок дат був, але зрозуміти не вдалось (сигнал для якості даних); `TRUE` — формат розпізнано, включно з `Ongoing` і порожнім полем. Супутник: `scripts/check_dates.py` |
| `prize_total` | VARCHAR | так | **Raw-текст** призового фонду для показу. **Відомий дефект F7 (виправлено в етапі 19):** `'Unknown'` більше не записується — невідоме стає `NULL`. Число звідси НЕ береться: див. `prize_amount` |
| `prize_amount` | DOUBLE | так | **Числовий призовий фонд** (міграція `v4`, парсер `src/scraper/prize_parser.py`): `10000`, `1500000` для `1.5M`. `NULL` = не вдалося зрозуміти. **Жодних конвертацій валют** — число і валюта лежать окремо |
| `prize_currency` | VARCHAR | так | Валюта з того самого рядка: `USD`/`EUR`/`UAH`/`GBP`/… або `NULL`, якщо не вказана |
| `participant_count` | INTEGER | так | Кількість учасників зі сторінки хакатону. **Правило «невідомо ≠ нуль» (F7):** відсутність даних → `NULL`, а `0` означає **реальне «нуль учасників»**. Історичні `0` (87/87) перетворено на `NULL` міграцією `v4` |
| `themes` | VARCHAR | **ні** | **JSON-масив рядків** у VARCHAR: `["AI","Sustainability"]` (пишеться через `json.dumps`) |
| `sponsors` | VARCHAR | **ні** | **JSON-масив** назв спонсорів; порожній масив `[]` = спонсорів не знайдено |
| `judging_criteria` | VARCHAR | так | Вільний текст критеріїв оцінювання (зі сторінки) |
| `judges_info` | VARCHAR | так | Склад суддів; **NULL у 87/87** — поле практично не заповнюється |
| `scraped_at` | TIMESTAMP | **ні** | `DEFAULT current_timestamp` — коли рядок зібрано |

**Зв'язок:** один хакатон → багато проєктів (`projects.hackathon_id → hackathons.id`).
Історично: 87 хакатонів, з яких **42 мають проєкти**.

---

## 2. Таблиця `projects` (16 колонок)

| Колонка | Тип | NULL дозволений? | Семантика / допуск |
|---|---|---|---|
| `id` | VARCHAR PK | **ні** | `uuid5(NAMESPACE_URL, project_url)` |
| `hackathon_id` | VARCHAR NOT NULL | **ні** | `→ hackathons.id` |
| `title` | VARCHAR | **ні** | Назва проєкту |
| `description` | TEXT | **ні** | Опис; мінімальна довжина для аналізу — 10 символів (фільтр у `feature_store`) |
| `tech_tags` | VARCHAR | **ні** | **JSON-масив**: `["python","angular.js"]`; `[]` = тегів немає (11 проєктів) |
| `team_size` | INTEGER | **ні** | Розмір команди; `0` = невідомо (історичне порушення NULL≠0) |
| `likes` | INTEGER | **ні** | Лайки на Devpost; `0` = реально нуль або невідомо (не розрізняється) |
| `github_url` | VARCHAR | так | **NULL у 697/2519 (27.7%)** — репозиторію немає. **Відомий дефект F9:** відсутність GitHub не відрізняється від «репозиторій порожній». Не плутати з колонкою has_github у features |
| `demo_url` | VARCHAR | так | Посилання на демо; NULL у 199/2519 |
| `is_winner` | BOOLEAN | **ні** | **Див. §3 — робоча дефініція «переможець».** `FALSE` ≠ «програв», а частіше «даних про трек немає» |
| `prize_track` | VARCHAR | так | Текст номінації/треку; **NULL у 2371/2519** = трек не визначено. Класифікація — §3 |
| `win_score` | FLOAT | так | **NULL у 2519/2519** — поле не заповнюється скрапером (порожнє за замовчуванням) |
| `readme_length` | INTEGER | **ні** | Довжина README; **`0` = невідомо/немає**, не «порожній README з нулем символів» |
| `commit_count_48h` | INTEGER | **ні** | Коміти за 48 год; `0` = невідомо або немає активності (не розрізняється) |
| `project_url` | VARCHAR | **ні** | Унікальний URL проєкту на Devpost |
| `scraped_at` | TIMESTAMP | **ні** | Коли зібрано |

**Історичний стан (2026-12-01):** 2519 проєктів; 697 без GitHub; `win_score` не
заповнюється жодним кодом (перевірено: немає `INSERT` у цю колонку).

---

## 3. Робоча дефініція «переможець»

```sql
is_winner = (prize_track IS NOT NULL)
```

Тобто: **`is_winner = TRUE` означає «у цього проєкту є текст номінації/треку»**,
а не «виграв приз». Це свідомий компроміс скрапера (етап 20 має уточнити).

### 3.1 Класифікація `prize_track` (виміряно на 2026-12-01)

| Клас | Правило (case-insensitive підрядок) | Рядків | Приклади |
|---|---|---|---|
| **`participation`** | `participation`, `certificate`, `completion`, `participant`, `honorary participation`, `genuine effort` | **58** | `Participation Prize` (21), `Participation & Completion Recognition` (16), `Participation` (11), `Participation Certificates` (4), `Honorary Participation`, `Participant` |
| **`award`** | решта: місця (`1st/2nd/3rd`, `place`, `runner up`), трекові й спеціальні нагороди (`best …`, `award`, `champion`, `prize`, `honourable mention`, `finalist`) | **90** | `First Place – Frostbyte Champion`, `Best Use of Gemini API`, `Honorable Mention`, `3rd Prize`, `Google Swag Kit` |
| **NULL** | `prize_track IS NULL` | **2371** | трек не визначено → `is_winner = FALSE` |

**Розподіл серед `is_winner = TRUE` (148 рядків):** 90 award + 58 participation.

### 3.2 Відомі неоднозначності (чесно, без припущень)

* **`participation` — це шум у мітці для задачі «прогноз перемоги»** (факт F8):
  58 із 148 «переможців» отримали визнання участі, а не нагороду. Етап 20
  планує правило `award_type` (`grand/track/participation/none`) і чистку міток.
* **Неоднозначні значення, які правило відносить до `award`, але це не місце:**
  `Internship Opportunities`, `Interview Cake Prize`, `Top 10 Rankings - Mentoring`,
  `Finalist Certificate + Custom .xyz Domain` (містить «certificate», але це
  приз), `Certificate of Highest Distinction`.
* **Артефакти парсера:** `Domain Excellence s (10 Categories)`, `People's Coice`
  (опечатка на Devpost), `Advanced | Mathematics` — зберігаються як є, не нормалізуються.
* **Правило не впізнає:** `Swag Kit` без контексту, `Genuine Effort- All in!`
  (відносить до `participation` через «effort»? — **ні**: правило шукає
  `genuine effort` ✓ → participation).

### 3.3 Вплив на навчання

* `is_winner` — цільова змінна `feature_store` (`FEATURE_TARGET`).
* Баланс класів: **148 / 2519 ≈ 5.9%** позитивів, з яких ~39% — `participation`.
* **Не рахувати `participation` як перемогу без усвідомленого рішення** —
  інакше модель вчиться передбачати «отримати сертифікат учасника».

---

## 4. Таблиця `features` (24 колонки; **зараз 0 рядків** — F5)

Стан на 2026-12-01: таблиця порожня, хоча DDL і код обчислення існують
(`src/analyzer/feature_extractor.py`, `src/ml/feature_store.py`). Backfill — етап 29.

**Правило NULL≠0 тут порушено історично:** `readme_length=0`, `commit_count_48h=0`
означають «невідомо», бо GitHub-дані відсутні для 27.7% проєктів.

| Колонка | Тип | NULL | Семантика |
|---|---|---|---|
| `project_id` | VARCHAR PK | ні | `→ projects.id` |
| `uses_sponsor_tech` | BOOLEAN | ні | Технологія спонсора згадана в тегах/описі |
| `tech_count` | INTEGER | ні | Кількість технологічних тегів |
| `has_social_angle` | BOOLEAN | ні | Ключові слова health/education/sustainability в описі |
| `description_length` | INTEGER | ні | Довжина опису в символах |
| `novelty_score` | FLOAT | ні | Схожість з попередніми переможцями (0…1) |
| `has_github` | BOOLEAN | ні | Чи є GitHub-посилання (джерело: `projects.github_url`) |
| `readme_length` | INTEGER | ні | Довжина README; **0 = невідомо** |
| `commit_count_48h` | INTEGER | ні | Активність розробки; **0 = невідомо** |
| `final_score` | FLOAT | так | Проміжний бал скрапера; практично не заповнюється |
| `sponsor_challenge_match` | BOOLEAN | ні | Проєкт подано в sponsor-challenge трек |
| `has_video_demo` | BOOLEAN | ні | Додано міграцією `v1` (`ALTER TABLE … ADD COLUMN`) |
| `competition_density` | FLOAT | ні | Густота конкуренції (учасники / 40) |
| `prize_numeric` | INTEGER | ні | Числовий призовий фонд, витягнутий з тексту |
| `semantic_pca_1` | FLOAT | ні | Компонента PCA 1 від Sentence-BERT ембедингів |
| `semantic_pca_2` | FLOAT | ні | Компонента PCA 2 |
| `semantic_pca_3` | FLOAT | ні | Компонента PCA 3 |
| `github_stars` | INTEGER | ні | Зірки репозиторію; **0 = невідомо** |
| `repo_size`, `repo_issues` | INTEGER | ні | Розмір/ісшу репозиторію; **0 = невідомо** |
| `days_before_deadline` | INTEGER | ні | Днів до дедлайну (**залежить від `end_date` → див. F6**) |
| `prize_per_team` | FLOAT | ні | Приз на команду |
| `organizer_reputation` | INTEGER | ні | Рейтинг організатора |
| `has_video` | BOOLEAN | ні | Дубль `has_video_demo` (додано міграцією `v1` заднім числом) |

**Набір ознак моделі — окремо від цієї таблиці:** `config/features.py`
(`ML_FEATURES`, 18 штук у порядку навчання) — саме він є джерелом правди для
навчання, а не перелік колонок вище (гард: `tests/unit/test_feature_store.py`).

---

## 5. Супутні таблиці (контракт коротко)

| Таблиця | Призначення | Ключове обмеження |
|---|---|---|
| `predictions` | Збережені прогнози (3 ідеї + ТЗ) | `idea_N_description` — **JSON у VARCHAR**; розбір у `routes_ml.safe_parse` |
| `feedback` | Факт результату хакатону (`won`, `actual_place`) | Заповнюється вручну з інтерфейсу; джерело для перенавчання (етапи 36, 52) |
| `experiments` | Журнал тренувань | Заповнює `experiment_tracker` |
| `ai_calls` | Метрики ШІ (міграція `v2`) | `latency_ms` ≥ 0; `schema_ok/first_pass` NULL = не застосовувалось |
| `audit_log` | Журнал мутативних запитів | Очищується лише разом з БД; тестові записи можуть потрапляти (етап 10) |

---

## 6. Правила зміни контракту

1. Змінюєш DDL у `src/db.py` → оновлюєш цей документ **тим самим комітом**.
2. `tests/unit/test_data_contract.py` має бути зеленим (перевірка колонок).
3. Нова міграція = новий індекс у `MIGRATIONS` + `schema_version`.
4. Порушення NULL≠0 в історичних даних **фіксується тут як відомий дефект**
   (з номером факту F… і етапом виправлення), а не «виправляється мовчки».
