"""Тести розбиття без витоку (етап 32 PLAN_64).

Приймання етапа:
  * тест, що **жоден `hackathon_id` не перетинається** між train/test;
  * **калібрування не бачить тесту** (перевірка кодом/тестом).

Друге — структурний тест: витік калібрування живе в `train_ensemble.py`
(`CalibratedClassifierCV(...).fit(X_test, y_test)` до етапа 32), і ловити
його поведінково складно (треба навчати ансамбль). Тому перевіряємо
**джерело**: код не має викликати `fit` на тестовій вибірці.

Синтетичні дані, а не реальні: `data/` у `.gitignore`, тож у CI
виробничої БД немає (інцидент етапа 31 — «працює вдома»).
"""
import numpy as np
import pandas as pd
import pytest

from src.ml.splitter import (
    assert_no_leak,
    calibration_split,
    group_temporal_split,
)

# Синтетичні дані: 12 хакатонів, по 5 проєктів, хронологічно
N_HACK, PER_HACK = 12, 5


def _synthetic_groups(n_hack=N_HACK, per_hack=PER_HACK, seed=0):
    rng = np.random.default_rng(seed)
    hids, times = [], []
    for h in range(n_hack):
        base = np.datetime64("2026-01-01") + np.timedelta64(h * 10, "D")
        for _ in range(per_hack):
            hids.append(f"hack_{h:03d}")
            # Проєкти одного хакатону — в межах одного дня (різні години)
            times.append(base + np.timedelta64(int(rng.integers(0, 24)), "h"))
    return np.array(hids), np.array(times, dtype="datetime64[ns]")


# ── Приймання: жоден hackathon_id не перетинається ────────────────────


def test_no_hackathon_leaks_between_splits():
    """Приймання: жоден `hackathon_id` не потрапляє в обидва боки."""
    hids, times = _synthetic_groups()
    train_idx, test_idx = group_temporal_split(hids, times, test_fraction=0.25)

    in_train = set(hids[train_idx])
    in_test = set(hids[test_idx])

    assert in_train and in_test, "обидві частини мають бути непорожніми"
    assert not (in_train & in_test), (
        f"ВИТІК: хакатони в обох боках: {sorted(in_train & in_test)}"
    )
    # Гард викликається без помилки — отже він погоджується з тестом
    assert_no_leak(hids, train_idx, test_idx)


def test_split_is_temporal():
    """Хронологія: усі train-хакатони СТАРІШІ за тестові."""
    hids, times = _synthetic_groups()
    train_idx, test_idx = group_temporal_split(hids, times, test_fraction=0.25)

    train_max = pd.to_datetime(times[train_idx]).max()
    test_min = pd.to_datetime(times[test_idx]).min()
    assert train_max < test_min, (
        f"витік у часі: train_max={train_max} >= test_min={test_min}"
    )


def test_grouping_preserves_whole_groups():
    """Кількість хакатонів у частині — ціла, «нарізка» груп заборонена."""
    hids, times = _synthetic_groups(n_hack=10, per_hack=4)
    train_idx, test_idx = group_temporal_split(hids, times, test_fraction=0.3)

    counts_train = pd.Series(hids[train_idx]).value_counts()
    counts_test = pd.Series(hids[test_idx]).value_counts()
    # Кожен хакатон у частині має ВСІ свої проєкти (4), а не частину
    assert (counts_train == 4).all(), f"train розрізав групи: {counts_train.to_dict()}"
    assert (counts_test == 4).all(), f"test розрізав групи: {counts_test.to_dict()}"


def test_assert_no_leak_raises_on_purpose():
    """Гард має ЛОВИТИ витік, а не мовчати (інакше він не гард)."""
    hids, times = _synthetic_groups()
    train_idx, test_idx = group_temporal_split(hids, times, test_fraction=0.25)

    # Штучно створюємо витік: додаємо тестовий хакатон у train
    hacked_train = np.concatenate([train_idx, test_idx[:1]])
    with pytest.raises(AssertionError, match="ВИТІК ДАНИХ"):
        assert_no_leak(hids, hacked_train, test_idx)


def test_single_hackathon_cannot_be_split():
    """Один хакатон розділити неможливо без витоку — весь у train.

    Краще чесний train без тесту, ніж тест із того самого хакатону
    (тоді метрика була б самоперевіркою).
    """
    hids, times = _synthetic_groups(n_hack=1, per_hack=8)
    train_idx, test_idx = group_temporal_split(hids, times, test_fraction=0.5)

    assert len(train_idx) == 8
    assert len(test_idx) == 0


def test_split_rejects_bad_inputs():
    """Чесні помилки замість тихого хибного розбиття."""
    hids, times = _synthetic_groups()

    with pytest.raises(ValueError, match="однакової довжини"):
        group_temporal_split(hids, times[:-1])

    with pytest.raises(ValueError, match="test_fraction"):
        group_temporal_split(hids, times, test_fraction=0.0)
    with pytest.raises(ValueError, match="test_fraction"):
        group_temporal_split(hids, times, test_fraction=1.0)


# ── Приймання: калібрування не бачить тесту ────────────────────────────


def test_calibration_split_is_disjoint_from_test():
    """Calibration береться з TRAIN і не перетинається з тестом."""
    n = 100
    train_idx = np.arange(70)      # train
    test_idx = np.arange(70, 100)  # test

    cal_train, cal = calibration_split(len(train_idx))

    # Calibration — всередині train (індекси відносні до train)
    assert set(cal) <= set(range(len(train_idx)))
    assert set(cal_train).isdisjoint(set(cal)), "calibration перетинається з fit"
    # І жодного індексу з тесту (які йдуть після train)
    assert set(cal).isdisjoint(set(test_idx)), "calibration побачила тест"


def test_calibration_takes_newest_of_train():
    """Калібрування бере КІНЕЦЬ train (найновіші), а не початок.

    Найновіші навчальні приклади найбільш подібні до тесту — саме вони
    дають чесну калібрування для «майбутнього». Якщо взяти початок,
    калібрування вчиться на найстаріших і схиляє ймовірності.
    """
    n = 100
    timestamps = pd.date_range("2026-01-01", periods=n, freq="D")

    cal_train, cal = calibration_split(n, timestamps=timestamps.to_numpy())

    cal_times = timestamps[cal]
    fit_times = timestamps[cal_train]
    assert cal_times.min() > fit_times.max(), (
        "calibration має бути НОВІШОЮ за fit-частину"
    )
    assert cal_times.max() == timestamps.max(), "calibration має містити найновіший приклад"


def test_calibration_is_disjoint_from_fit():
    """Жоден приклад не може бути і в навчанні, і в калібруванні."""
    cal_train, cal = calibration_split(200)
    assert len(cal_train) > 0 and len(cal) > 0
    assert set(cal_train).isdisjoint(set(cal))
    assert len(cal_train) + len(cal) == 200


def test_tiny_dataset_disables_calibration():
    """Замало даних -> калібрування вимкнено, а не «калибруємо на 2 точках»."""
    cal_train, cal = calibration_split(3)
    assert len(cal) == 0
    assert len(cal_train) == 3


# ── Приймання: витік калібрування в коді ──────────────────────────────


def test_calibration_never_sees_test_set():
    """СТРУКТУРНИЙ ГАРД: `train_ensemble` не калібрує на тесті.

    До етапа 32 там стояло `CalibratedClassifierCV(...).fit(X_test, y_test)`
    — isotonic-регресія вчилась на тестових мітках, і фінальна метрика
    ставала самоперевіркою. Поведінковий тест цього не зловить (треба
    навчати ансамбль), тому перевіряємо ДЖЕРЕЛО.
    """
    import re
    from pathlib import Path

    src = Path("src/ml/train_ensemble.py").read_text(encoding="utf-8")
    # Прибираємо коментарі: опис «БУЛО: ... .fit(X_test, y_test)» — це
    # документація виправлення, а не живий код. Без цього тест ловив би
    # власний коментар (перевірено: саме так і сталось).
    code = re.sub(r"#.*$", "", src, flags=re.M)

    # 1) Жодного `fit(... X_test ...)` чи `fit(... y_test ...)`
    fits_on_test = re.findall(
        r"\.fit\([^)]*X_test[^)]*\)|\.fit\([^)]*y_test[^)]*\)", code
    )
    assert not fits_on_test, (
        f"калібрування/навчання використовує тестову вибірку: {fits_on_test}"
    )

    # 2) Калібрування має викликатись на calibration-частині
    assert "CalibratedClassifierCV" in code, "калібрування прибрано — оновіть тест"
    assert "calibration_split" in code, (
        "калибрування не використовує окремий split — це і є витік"
    )
    assert ".fit(X_cal" in code, (
        "CalibratedClassifierCV має вчитись на X_cal, не на X_test"
    )

    # 3) І навчання базових моделей теж не на тесті
    assert re.search(r"rf\.fit\(X_fit", code), "rf має вчитись на X_fit"
    assert re.search(r"xgb\.fit\(X_fit", code), "xgb має вчитись на X_fit"


def test_random_state_is_fixed_everywhere():
    """④ `random_state` зафіксовано — інакше два прогони не порівнянні."""
    from pathlib import Path

    src = Path("src/ml/train_ensemble.py").read_text(encoding="utf-8")

    # Optuna sampler без seed = випадкові гіперпараметри щоразу
    assert "TPESampler(seed=" in src, (
        "Optuna створюється без seed — гіперпараметри будуть випадковими"
    )
    # Випадкових виборів без seed бути не повинно
    assert "random_state=42" in src
    assert "StratifiedKFold(n_splits=3, shuffle=True, random_state=42)" in src


def test_smote_stays_inside_the_fold():
    """② SMOTETomek — всередині фолда, а не на всіх даних перед CV.

    У `train_ensemble` SMOTE свідомо прибрано (замінено на
    `class_weight='balanced'`) — бо `fit_resample` на всіх даних перед
    CV дав би синтетичні приклади і в тест, і в train (витік).

    У `train_xgboost` SMOTE є, але ВСЕРЕДИНІ `ImbPipeline` — sklearn
    клонує пайплайн для кожного фолда, тож resample бачить лише train.
    """
    from pathlib import Path as _Path

    ens = _Path("src/ml/train_ensemble.py").read_text(encoding="utf-8")
    assert "SMOTE" not in ens or "заміна SMOTE" in ens, (
        "SMOTE повернувся в train_ensemble — перевірте, що він НЕ перед CV"
    )

    xgb_src = _Path("src/ml/train_xgboost.py").read_text(encoding="utf-8")
    # SMOTE має бути в пайплайні, а не окремим fit_resample ПЕРЕД CV
    assert "ImbPipeline" in xgb_src, "SMOTE має бути в ImbPipeline"
    assert "cross_val_score(pipeline" in xgb_src, (
        "CV має йти по пайплайну — тоді SMOTE вчиться лише на train-фолді"
    )
