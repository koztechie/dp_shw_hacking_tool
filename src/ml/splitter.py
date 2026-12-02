"""Розбиття даних без витоку (етап 32 PLAN_64).

**Три способи, якими розбиття може збрехати** — і як тут кожен закритий:

  1. **Витік по хакатону.** Проєкти одного хакатону мають СПІЛЬНІ ознаки
     (`prize_numeric`, `competition_density`, `organizer_reputation`).
     Якщо хакатон потрапив і в train, і в test — модель «пам'ятає» його
     і метрика завищується. Рішення: **групування по `hackathon_id`** —
     цілий хакатон завжди в одному боці.

  2. **Витік у часі.** `TimeSeriesSplit` не дає моделі побачити майбутнє,
     але НЕ групує. Рішення: сортуємо **хакатони** за їхнім часом і
     віддаємо останні цілком у тест — групування й час разом.

  3. **Витік калібрування.** `CalibratedClassifierCV(cv="prefit")` вчиться
     на тій самій вибірці, де потім оцінюється метрика (у `train_ensemble`
     це був `X_test` — див. етап 32). Рішення: **окремий `calibration`
     спліт** із `train`, тест калібрування НЕ бачить.

Усі рішення фіксують `random_state` — без нього два прогони дають різні
розбиття, і «чи покращилось?» стає невідповіддю на випадковість.
"""
import numpy as np
import pandas as pd

# Фіксований seed для будь-якого випадкового вибору в розбитті.
# Один на весь модуль: різні seed'и для train/test і calibration
# означали б, що ми не можемо відтворити результат.
RANDOM_STATE = 42

# Частка train, яка йде на калібрування (з кінця train — за часом).
CALIBRATION_FRACTION = 0.2


def group_temporal_split(
    hackathon_ids,
    timestamps,
    test_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Групований temporal split: цілий хакатон — у ВЕСЬ один бік.

    Алгоритм:
      1. кожному хакатону ставимо «час» = **максимальний** `scraped_at`
         його проєктів (коли скрапінг цього хакатону завершився);
      2. сортуємо хакатони за цим часом (хронологічно);
      3. останні `test_fraction` хакатонів (за часом) → тест.

    ЧОМУ МАКСИМУМ, а не середній: якщо взяти середній, проєкти одного
    хакатону можуть мати різні часи скрапінгу, і група розійдеться по
    кордону — тоді групування втрачає сенс. Максимум гарантує: весь
    хакатон потрапляє в бік свого «найдавнішого» завершення.

    ГАРАНТІЯ: жоден `hackathon_id` не перетинається між train і test
    (перевіряється тестом `test_no_hackathon_leaks_between_splits`).
    """
    if len(hackathon_ids) != len(timestamps):
        raise ValueError(
            f"hackathon_ids ({len(hackathon_ids)}) і timestamps "
            f"({len(timestamps)}) мають бути однакової довжини"
        )
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction має бути в (0, 1), отримано {test_fraction}")

    df = pd.DataFrame({
        "hackathon_id": np.asarray(hackathon_ids),
        "ts": pd.to_datetime(np.asarray(timestamps)),
    })
    if df.empty:
        return np.array([], dtype=int), np.array([], dtype=int)

    # Час хакатону = максимальний scraped_at його проєктів
    h_times = df.groupby("hackathon_id")["ts"].max().sort_values()
    n_hack = len(h_times)
    if n_hack < 2:
        # Один хакатон розділити неможливо без витоку — весь у train.
        # Краще чесний train без тесту, ніж тест із того самого хакатону.
        return np.arange(len(df), dtype=int), np.array([], dtype=int)

    n_test_hack = max(1, int(round(n_hack * test_fraction)))
    n_test_hack = min(n_test_hack, n_hack - 1)  # щоб train не лишився порожнім
    test_hacks = set(h_times.index[-n_test_hack:])

    is_test = df["hackathon_id"].isin(test_hacks).to_numpy()
    test_idx = np.flatnonzero(is_test)
    train_idx = np.flatnonzero(~is_test)

    # Хронологія: усі train-хакатони мають бути СТАРІШИМИ за тестові
    train_max = df.iloc[train_idx]["ts"].max()
    test_min = df.iloc[test_idx]["ts"].min()
    if train_max > test_min:
        raise AssertionError(
            f"витік у часі: train містить хакатон після початку тесту "
            f"(train_max={train_max}, test_min={test_min})"
        )

    return train_idx, test_idx


def calibration_split(
    n_samples: int,
    timestamps=None,
    fraction: float = CALIBRATION_FRACTION,
) -> tuple[np.ndarray, np.ndarray]:
    """Ділить TRAIN на навчання і калібрування (без витоку в тест).

    `CalibratedClassifierCV(cv="prefit")` вчиться на переданій вибірці.
    Якщо передати туди `X_test` — калібрування побачить тестові мітки, і
    подальша оцінка на тесті стане самоперевіркою (саме так було в
    `train_ensemble.py` до етапа 32).

    Тут калібрування бере **кінець train за часом** — останні
    `fraction` навчальних прикладів. Тест при цьому не чіпається взагалі.
    """
    if n_samples < 5:
        # Замало для калібрування: віддаємо все навчанню, бо
        # CalibratedClassifierCV на 2-3 прикладах не має сенсу.
        return np.arange(n_samples, dtype=int), np.array([], dtype=int)

    n_cal = int(round(n_samples * fraction))
    n_cal = min(max(n_cal, 1), n_samples - 2)  # і train, і cal >= 2

    if timestamps is not None:
        # За часом: останні n_cal → калібрування
        order = np.argsort(np.asarray(timestamps), kind="stable")
        cal_idx = np.sort(order[-n_cal:])
        train_idx = np.sort(order[:-n_cal])
    else:
        # Без часу: берімо хвіст у ПОЧАТКОВОМУ порядку (дані вже
        # відсортовані хронологічно споживачем — див. докстрінг splitter)
        train_idx = np.arange(n_samples - n_cal, dtype=int)
        cal_idx = np.arange(n_samples - n_cal, n_samples, dtype=int)

    return train_idx, cal_idx


def assert_no_leak(
    hackathon_ids,
    train_idx,
    test_idx,
    name: str = "train/test",
) -> None:
    """Гард: жоден хакатон не перетинається між частинами.

    Викликається І з коду навчання, І з тестів. Це структурний гард
    витоку: якщо хтось змінить split на негрупований, він отримає
    чесну помилку, а не завищену метрику.
    """
    ids = np.asarray(hackathon_ids)
    if len(train_idx) == 0 or len(test_idx) == 0:
        return  # одна порожня частина не може «перетинатись»
    in_train = set(ids[train_idx])
    in_test = set(ids[test_idx])
    overlap = in_train & in_test
    if overlap:
        preview = sorted(str(x) for x in list(overlap)[:5])
        raise AssertionError(
            f"ВИТІК ДАНИХ: {len(overlap)} хакатонів потрапили в {name} "
            f"одночасно: {preview}... Проєкти одного хакатону мають спільні "
            f"ознаки, тож таке розбиття завищує метрику."
        )
