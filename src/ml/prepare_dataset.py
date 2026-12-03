import sys
from pathlib import Path


from src.logger import logger  # noqa: E402
from src.ml.feature_store import LightweightFeatureStore  # noqa: E402
# Етап 32 PLAN_64: групування по хакатонах + гард витоку. `TimeSeriesSplit`
# сам по собі НЕ групує — проєкти одного хакатону могли потрапити в обидва
# боки, і метрика завишувалась через спільні ознаки хакатону.
from src.ml.splitter import assert_no_leak, group_temporal_split  # noqa: E402

# Колонки, які НІКОЛИ не є ознаками: ключ групування і службові поля.
# Без явного виключення `hackathon_id` потрапив би в X як категоріальна
# змінна — і це був би ще один витік (модель вчила б ідентифікатор групи).
NON_FEATURE_COLUMNS = ("hackathon_id", "scraped_at")


def prepare_dataset():
    logger.info("Модель тестується тільки на майбутніх даних — як у реальному житті.")
    try:
        store = LightweightFeatureStore()
        # 1. Автоматично робимо Parquet-зліпок перед кожним перенавчанням (Feature Versioning)
        store.snapshot_features()
        # 2. Отримуємо дані з перевіркою Data Quality (Feature Monitoring)
        df = store.get_training_data()
    except Exception as e:
        logger.error(f"Помилка Feature Store: {e}")
        raise e

    if df.empty:
        raise ValueError("Датасет порожній!")

    # КРИТИЧНИЙ ФІКС: Явне сортування за часом перед split
    # Feature Store вже сортує за scraped_at DESC, але гарантуємо це тут
    if "scraped_at" not in df.columns:
        raise ValueError(
            "scraped_at відсутній — temporal split неможливий. "
            "Fallback на випадкове розбиття прибрано в етапі 32: він "
            "ховав витік, роблячи «майбутнє» випадково перемішаним."
        )

    df = df.sort_values("scraped_at", ascending=True).reset_index(drop=True)
    df = df.fillna(0)

    bool_cols = [
        "uses_sponsor_tech",
        "has_social_angle",
        "has_github",
        "sponsor_challenge_match",
        "has_video_demo",
        "is_winner",
    ]
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)

    X = df.drop("is_winner", axis=1)
    y = df["is_winner"]

    # Етап 32 PLAN_64: ГРУПОВАНИЙ temporal split замість голого
    # TimeSplit. Попередня версія гарантувала «не бачити майбутнє», але НЕ
    # групувала по хакатонах: проєкти одного хакатону мають спільні ознаки
    # (prize_numeric, competition_density, organizer_reputation), тож
    # хакатон у train і test давав моделі можливість «пам'ятати» його —
    # завищена метрика без жодної реальної якості.
    train_idx, test_idx = group_temporal_split(
        df["hackathon_id"].to_numpy(),
        df["scraped_at"].to_numpy(),
        test_fraction=0.2,
    )
    if len(test_idx) == 0:
        raise ValueError(
            "Тестова вибірка порожня: замало хакатонів для групованого split"
        )
    # Структурний гард витоку — викликається І тут, І тестом
    assert_no_leak(df["hackathon_id"].to_numpy(), train_idx, test_idx)

    # Oзнаки: БЕЗ `hackathon_id` (ключ групування, не ознака) і БЕЗ
    # `scraped_at` (час скрапінгу — подив. докстрінг NON_FEATURE_COLUMNS)
    feature_cols = [c for c in X.columns if c not in NON_FEATURE_COLUMNS]
    X = X[feature_cols]

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    print("=== ПІДГОТОВКА ДАТАСЕТУ (Grouped Temporal Split) ===")
    print(f"Тренування на МИНУЛОМУ: {len(X_train)} проектів")
    print(f"Тестування на МАЙБУТНЬОМУ: {len(X_test)} проектів")
    print(f"Win rate train: {y_train.mean() * 100:.2f}% | Win rate test: {y_test.mean() * 100:.2f}%")

    # Перевірка на look-ahead bias
    if y_test.mean() > y_train.mean() * 1.5:
        logger.warning(
            f"🚨 Підозра на look-ahead bias! Win rate test ({y_test.mean() * 100:.2f}%) "
            f"значно вищий за train ({y_train.mean() * 100:.2f}%)"
        )

    return X_train, X_test, y_train, y_test

def prepare_dataset_full():
    """Повертає весь датасет для крос-валідації та фінального тренування."""
    try:
        store = LightweightFeatureStore()
        df = store.get_training_data()
    except Exception as e:
        logger.error(f"Помилка Feature Store: {e}")
        raise e

    if df.empty:
        raise ValueError("Датасет порожній!")

    # Етап 32 PLAN_64: прибираємо НЕ ознаки. Раніше тут падав лише
    # `scraped_at`, а `hackathon_id` (доданий для групованого split)
    # лишався б у X — категоріальний ідентифікатор групи як ознака.
    # Це був би витік: модель вчила б «хакатон №Х», а не ознаки проєкту.
    for col in NON_FEATURE_COLUMNS:
        if col in df.columns:
            df = df.drop(col, axis=1)

    df = df.fillna(0)

    bool_cols = [
        "uses_sponsor_tech",
        "has_social_angle",
        "has_github",
        "sponsor_challenge_match",
        "has_video_demo",
        "is_winner",
    ]
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)

    X = df.drop("is_winner", axis=1)
    y = df["is_winner"]

    # Гард: жодної не-ознаки в X (див. NON_FEATURE_COLUMNS)
    leaked = set(NON_FEATURE_COLUMNS) & set(X.columns)
    assert not leaked, f"не-ознаки потрапили в X: {sorted(leaked)}"

    # Етап 36: dtype-сумісність зі SMOTE.
    #
    # Знайдено під час запуску `train_xgboost` (наявний баг, не регресія):
    # після етапа 24 три колонки стали **nullable Int32** (`readme_length`,
    # `commit_count_48h`, `github_stars` — «відсутнє ≠ нуль», NULL замість 0).
    # SMOTETomek інтерполює значення, а потім намагається повернути їх у
    # ВХІДНИЙ dtype: `0.5` не каститься в `Int32` ->
    # `TypeError: cannot safely cast non-equivalent float64 to int32`,
    # і ВЕСЬ `cross_val_score` падає (усі фолди).
    #
    # Чому не прибираємо nullable: він потрібен для чесних NULL (етап 24).
    # Чому float64, а не int64: SMOTE все одно інтерполює у float, а
    # дерева/XGBoost не розрізняють int/float. Втрата інформації нульова —
    # NULL уже став 0 через `fillna`.
    X = X.astype("float64")

    return X, y


if __name__ == "__main__":
    prepare_dataset()
