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


def validate_columns(columns) -> list:
    """Повертає список колонок, яких немає в ML_FEATURES (має бути порожнім)."""
    missing = [c for c in columns if c not in ML_FEATURES]
    return missing


if __name__ == "__main__":  # швидка самоперевірка: python -m config.features
    print(f"Ознак: {len(ML_FEATURES)} (features: {len(DB_FEATURE_COLUMNS)}, "
          f"projects: {len(PROJECT_FEATURE_COLUMNS)})")
    assert len(ML_FEATURES) == len(DB_FEATURE_COLUMNS) + len(PROJECT_FEATURE_COLUMNS)
    assert FEATURE_TARGET not in ML_FEATURES
    print("OK")
