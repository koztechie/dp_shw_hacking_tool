"""
Єдине джерело істини (Single Source of Truth) для ML-ознак нашої моделі.

Споживачі:
  - src/ml/feature_store.py  — побудова SELECT для навчання;
  - src/ml/train_*.py, predictor.py — звірка колонок із навченою моделлю;
  - tests/ — перевірка, що список ознак не «поплив».

⚠️ ПОРЯДОК ВАЖЛИВИЙ: колонки мають іти саме в цьому порядку, бо саме так
їх бачила модель під час навчання. Нову ознаку додавайте в КІНЕЦЬ
відповідної групи і лише разом із перенавчанням (етапи 30/35 PLAN_64).
"""

# Ознаки, які зберігаються в таблиці `features` (порядок = порядок навчання)
DB_FEATURE_COLUMNS = (
    "uses_sponsor_tech",       # bool: технологія спонсора згадана в тегах/описі
    "tech_count",              # int: кількість технологічних тегів
    "has_social_angle",        # bool: healthcare / education / sustainability в описі
    "description_length",      # int: довжина опису в символах
    "has_github",              # bool: чи є GitHub-посилання
    "readme_length",           # int: довжина README (proxy якості документації)
    "commit_count_48h",        # int: активність розробки за 48 годин
    "novelty_score",           # float: схожість з попередніми переможцями
    "sponsor_challenge_match", # bool: чи подано в sponsor challenge трек
    "has_video_demo",          # bool: чи є відео-демо
    "competition_density",     # float: густота конкуренції в треку
    "prize_numeric",           # int: числовий призовий фонд
    "semantic_pca_1",          # float: семантична компонента (Sentence-BERT + PCA)
    "semantic_pca_2",
    "semantic_pca_3",
    "github_stars",            # int: зірки репозиторію
    # Етап 24 PLAN_64: чи метрики GitHub ВЗАГАЛІ знято. Без цього прапора
    # NULL у `readme_length` для моделі не відрізнявся б від «репозиторій є,
    # але API відповів лімітом» — а це різні ситуації. Місце — в КІНЦІ,
    # бо порядок ознак фіксує навчання (див. докстрінг вище).
    "github_metrics_available",  # bool
)

# Ознаки, які беруться з таблиці `projects`
PROJECT_FEATURE_COLUMNS = (
    "likes",                   # int: лайки
    "team_size",               # int: розмір команди
)

# Повний замовлений набір ознак моделі: DB-ознаки, потім projects-ознаки.
ML_FEATURES = {
    "uses_sponsor_tech": bool,
    "tech_count": int,
    "has_social_angle": bool,
    "description_length": int,
    "has_github": bool,
    "readme_length": int,
    "commit_count_48h": int,
    "novelty_score": float,
    "sponsor_challenge_match": bool,
    "has_video_demo": bool,
    "competition_density": float,
    "prize_numeric": int,
    "semantic_pca_1": float,
    "semantic_pca_2": float,
    "semantic_pca_3": float,
    "github_stars": int,
    # Етап 24: прапор у КІНЦІ групи DB-ознак — бо `ML_FEATURES` будується як
    # `DB_FEATURE_COLUMNS + PROJECT_FEATURE_COLUMNS`, і порядок має збігатися.
    "github_metrics_available": bool,
    "likes": int,
    "team_size": int,
}

# Цільова змінна
FEATURE_TARGET = "is_winner"


# ── Обчислені, але НЕ вибрані для ML (етап 29 PLAN_64) ──────────────────
#
# `extract_features` обчислює **21** поле, з яких у `ML_FEATURES` потрапляє
# **16** (решта 3 ознак — `semantic_pca_*` — обчислюються окремо в
# `batch_features` через PCA, і теж у `ML_FEATURES`). П'ять полів
# ЗБЕРІГАЮТЬСЯ в таблиці `features`, але модель їх не бачить.
#
# **Рішення етапа 29: зберігати, не вибирати.** Обґрунтування:
#
#   1. Вони вже обчислюються **безкоштовно** — частина того самого виклику
#      `extract_features`, який і так виконується. «Перестати рахувати» не
#      економить нічого, але **втрачає дані**.
#   2. Видалити їх із БД = втрата без повного перерахунку (а перерахунок
#      потребує ембеддингів MiniLM).
#   3. Включати в `ML_FEATURES` можна **лише разом із перенавчанням**
#      (див. докстрінг вище, етапи 30/35) і **з порівнянням метрик**.
#      Рішення без навчання — це здогадка, а не рішення.
#   4. Остаточне рішення про їхню долю належить **етапу 30** («матриця
#      доступності», `PREHOC_FEATURES` / `ALL_FEATURES`), де ці поля будуть
#      оцінені в контексті pre-hoc vs post-hoc.
#
# Чому саме ці п'ять не потрапили в `ML_FEATURES` (стан на етап 29):
#
#   repo_size, repo_issues     метрики репозиторію; `github_stars` уже
#                              вибрано, а `github_metrics_available` дає
#                              прапор «чи знято метрики взагалі».
#   days_before_deadline       час між скрапінгом і дедлайном; може бути
#                              цінною, але потребує перевірки на витік
#                              даних (leakage) перед включенням.
#   prize_per_team             ВИРОБНА ознака: prize_numeric / team_size,
#                              обидва вже вибрані -> мультиколінеарність.
#   organizer_reputation       кількість хакатонів організатора.
#
# Окремо — дві колонки, які НЕ обчислюються взагалі (задокументовано, щоб
# ніхто не вважав їх робочими):
#
#   final_score    **мертва**: записувалась завжди як `None` (0 із 6045).
#                  Запис прибрано з `batch_features` в етапі 29; колонка в
#                  DDL лишена, бо видалення = перестворення таблиці.
#   has_video      **незаповнювана**: додана міграцією v1 за рекомендацією
#                  `evolution_engine`, але `extract_features` її не пише —
#                  завжди FALSE. Не вибирати: `has_video_demo` уже є і вона
#                  вибрана (схожа ознака).
COMPUTED_BUT_UNUSED = (
    "repo_size",
    "repo_issues",
    "days_before_deadline",
    "prize_per_team",
    "organizer_reputation",
)

# Колонки `features`, які НІКОЛИ не заповнюються (див. коментарі вище).
# Їх НЕМАЄ в `ML_FEATURES` свідомо — це не «ще не додані», а «мертві».
NEVER_POPULATED_COLUMNS = (
    "final_score",
    "has_video",
)


def validate_columns(columns) -> list:
    """Повертає список колонок, яких немає в ML_FEATURES (має бути порожнім)."""
    missing = [c for c in columns if c not in ML_FEATURES]
    return missing


# ── Матриця доступності (етап 30 PLAN_64) ───────────────────────────────
#
# ГОЛОВНИЙ ЗАХИСТ ВІД «ВИТОКУ ОЗНАК МІЖ ТРЕНУВАННЯМ І ІНФЕРЕНСОМ» —
# головний клас дефектів цього проєкту.
#
# Проблема, яку це знімає: модель навчалась на ознаках з РЕАЛЬНИХ
# проєктів (де `commit_count_48h`, `github_stars`, `likes` — справжні
# числа), а на інференсі для НОВОЇ ідеї цих даних ще НЕ ІСНУЄ, тож
# `scorer` підставляв 0. Модель бачила розподіл «0 = поганий проєкт»
# під час навчання і «0 = ще не зроблено» під час прогнозу — одне й те
# саме число, два різних змісти. Саме це й робило передбачення битим.
#
# Два набори:
#
#   PREHOC_FEATURES  — існують на момент ГЕНЕРАЦІЇ ідеї (до хакатону).
#                      Це єдине, що `scorer` має підставляти для нових
#                      ідей. Тільки вони.
#   POSTHOC_FEATURES — існують ЛИШЕ після подання/хакатону. На інференсі
#                      їх немає — і вигадувати їх не можна.
#   ALL_FEATURES     — усе, що вміємо обчислити (ML + невибрані), для
#                      АНАЛІЗУ ІСТОРІЇ, коли дані вже зібрані.
#
# Незмінні (перевіряються в `__main__` і тестами):
#   PREHOC ∩ POSTHOC = ∅
#   PREHOC ∪ POSTHOC == ML_FEATURES   (кожна ознака моделі — рівно одна)
#   PREHOC ⊆ ALL_FEATURES
#
# ЧОМУ САМЕ ТАК (виміряно по ознаках `ML_FEATURES`):
#
#   PREHOC (12) — опис, теги, трек, призовий фонд, густота, організатор:
#     uses_sponsor_tech, tech_count, has_social_angle, description_length,
#     novelty_score, sponsor_challenge_match, competition_density,
#     prize_numeric, semantic_pca_1..3, team_size
#
#   POSTHOC (7) — github, коміти, лайки, демо:
#     has_github, readme_length, commit_count_48h, github_stars,
#     github_metrics_available, has_video_demo, likes
#
# Окремо: `days_before_deadline`, `prize_per_team`, `organizer_reputation`
# (див. `COMPUTED_BUT_UNUSED`) — теж PREHOC за часом появи, але їх НЕМАЄ
# в `ML_FEATURES`, тому вони не потрапляють у `PREHOC_FEATURES`: набір
# для скорингу — це «pre-hoc **і** відомий моделі», а не «просто pre-hoc».
PREHOC_FEATURES = (
    "uses_sponsor_tech",
    "tech_count",
    "has_social_angle",
    "description_length",
    "novelty_score",
    "sponsor_challenge_match",
    "competition_density",
    "prize_numeric",
    "semantic_pca_1",
    "semantic_pca_2",
    "semantic_pca_3",
    "team_size",
)

POSTHOC_FEATURES = (
    "has_github",
    "readme_length",
    "commit_count_48h",
    "github_stars",
    "github_metrics_available",
    "has_video_demo",
    "likes",
)

# Усе, що вміємо обчислити: модель (19) + невибрані (5) = 24.
# Для аналізу історії, коли дані вже зібрані — на відміну від
# `PREHOC_FEATURES`, який діє ЛИШЕ на момент генерації ідеї.
ALL_FEATURES = tuple(ML_FEATURES) + tuple(
    c for c in COMPUTED_BUT_UNUSED if c not in ML_FEATURES
)


if __name__ == "__main__":  # швидка самоперевірка: python -m config.features
    print(f"Ознак: {len(ML_FEATURES)} (features: {len(DB_FEATURE_COLUMNS)}, "
          f"projects: {len(PROJECT_FEATURE_COLUMNS)})")
    assert len(ML_FEATURES) == len(DB_FEATURE_COLUMNS) + len(PROJECT_FEATURE_COLUMNS)
    assert FEATURE_TARGET not in ML_FEATURES
    # Етап 29: «обчислені, але не вибрані» не мають перетинатися з ML
    overlap = set(COMPUTED_BUT_UNUSED) & set(ML_FEATURES)
    assert not overlap, f"не можуть бути і вибраними, і невибраними: {overlap}"
    # і не мають бути мертвими
    dead = set(COMPUTED_BUT_UNUSED) & set(NEVER_POPULATED_COLUMNS)
    assert not dead, f"мертві колонки не можуть бути в COMPUTED_BUT_UNUSED: {dead}"

    # Матриця доступності (етап 30)
    assert not (set(PREHOC_FEATURES) & set(POSTHOC_FEATURES)), (
        "ознака не може бути й pre-hoc, і post-hoc"
    )
    assert set(PREHOC_FEATURES) | set(POSTHOC_FEATURES) == set(ML_FEATURES), (
        "кожна ознака моделі має бути РІВНО однією з двох"
    )
    assert set(PREHOC_FEATURES) <= set(ALL_FEATURES), "PREHOC ⊄ ALL"
    print(f"Матриця: pre-hoc {len(PREHOC_FEATURES)} + "
          f"post-hoc {len(POSTHOC_FEATURES)} = {len(ML_FEATURES)} ML; "
          f"ALL {len(ALL_FEATURES)}")
    print("OK")
