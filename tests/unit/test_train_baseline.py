"""Тести чесного baseline (етап 31 PLAN_64).

Приймання етапа:
  * baseline-рядки в `metrics_history`;
  * висновок «модель X б'є/не б'є baseline» зафіксовано письмово.

Тести працюють на СИНТЕТИЧНИХ даних через підміну `_load_prehoc_dataset`:
реальні 5842 рядки обчислюються ~11 с, і кожен тест чекав би на них.
Саме навчання (LogisticRegression, StratifiedKFold) при цьому — СПРАВЖНЄ,
бо саме в ньому може бути дефект (наприклад, витік ознак через перемішку).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config.features import PREHOC_FEATURES
from src.ml import train_baseline as tb


def _synthetic(n=400, seed=42):
    """Ознаки, де частота позитивів ЗРОСТАЄ від `signal` — щоб логрегресія
    мала щось вивчити, інакше baseline_logreg == baseline_constant."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(0, 1, n)
    # 12 pre-hoc ознак: перша несе сигнал, решта — шум
    cols = {name: rng.normal(0, 1, n) for name in PREHOC_FEATURES}
    first = list(PREHOC_FEATURES)[0]
    cols[first] = signal
    X = pd.DataFrame(cols)
    # ймовірність позитиву залежить від signal -> логрегресія виграє
    p = 1 / (1 + np.exp(-1.5 * signal))
    y = pd.Series((rng.uniform(0, 1, n) < p).astype(int))
    # хронологія для temporal split
    scraped = pd.date_range("2026-01-01", periods=n, freq="h")
    df = X.copy()
    df["is_winner"] = y
    df["scraped_at"] = scraped
    return df


@pytest.fixture
def synthetic_data(monkeypatch):
    """Підміняє завантаження реальних даних синтетичними."""
    df = _synthetic()

    def fake_load():
        d = df.sort_values("scraped_at", ascending=True).reset_index(drop=True)
        d = d.drop(columns=["scraped_at"]).fillna(0)
        for col in d.select_dtypes(include="bool").columns:
            d[col] = d[col].astype(int)
        return d[list(PREHOC_FEATURES)], d["is_winner"].astype(int)

    monkeypatch.setattr(tb, "_load_prehoc_dataset", fake_load)
    return df


# ── Приймання: baseline-рядки в metrics_history ────────────────────────


def test_metrics_history_contains_baseline_rows(synthetic_data, tmp_path, monkeypatch):
    """Приймання: ДВА baseline-рядки з model="baseline_*" у JSONL."""
    from config.settings import SETTINGS

    monkeypatch.setattr(SETTINGS, "models_dir", tmp_path)

    results = tb.evaluate_baselines()
    out = tb.write_metrics(results)

    assert out == tmp_path / "metrics_history.jsonl"
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]

    names = [r["model"] for r in rows]
    assert names == ["baseline_constant", "baseline_logreg"], (
        "очікували рівно два baseline-рядки в заданому порядку"
    )
    assert all(n.startswith("baseline_") for n in names)

    # Формат має збігатися з train_xgboost.py (cv_pr_auc/f1_score/data_samples)
    for r in rows:
        for key in ("timestamp", "model", "cv_pr_auc", "f1_score", "data_samples"):
            assert key in r, f"немає обов'язкового поля {key}"
        assert 0.0 <= r["cv_pr_auc"] <= 1.0
        assert 0.0 <= r["f1_score"] <= 1.0
        assert r["data_samples"] == len(synthetic_data)
        # Додаткове поле етапа 31 — для звірки з F11
        assert "temporal_pr_auc" in r
        assert r["n_prehoc_features"] == len(PREHOC_FEATURES)

    # І повторний запуск ДОДАЄ, а не перезаписує (історія — це append)
    tb.write_metrics(results)
    rows2 = out.read_text(encoding="utf-8").splitlines()
    assert len(rows2) == 4, "metrics_history має накопичуватись, а не перезаписуватись"


def test_baseline_rows_are_appended_not_overwritten(synthetic_data, tmp_path, monkeypatch):
    """Історія метрик — накопичувальна (як у train_xgboost)."""
    from config.settings import SETTINGS

    monkeypatch.setattr(SETTINGS, "models_dir", tmp_path)
    f = tmp_path / "metrics_history.jsonl"
    f.write_text(json.dumps({"model": "xgboost_smotetomek", "cv_pr_auc": 0.5}) + "\n")

    tb.write_metrics(tb.evaluate_baselines())

    lines = f.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3, "наявний рядок чемпіона має лишитись"
    assert json.loads(lines[0])["model"] == "xgboost_smotetomek"


# ── Приймання: висновок зафіксовано письмово ──────────────────────────


def test_compare_with_f11_states_verdict(synthetic_data):
    """Приймання: висновок «б'є/не б'є» є ПИСЬМОВО і з числовими підставами."""
    results = tb.evaluate_baselines()
    report = tb.compare_with_f11(results)

    assert "ВИСНОВОК" in report
    # Обидва можливі вердикти мають бути передбачені текстом
    assert "baseline Б'Є ансамбль" in report or "ансамбль Б'Є baseline" in report
    # Числа, на яких ґрунтується висновок
    assert f"{tb.F11_ENSEMBLE_PR_AUC:.4f}" in report
    assert str(results["n_samples"]) in report
    assert "baseline_constant" in report and "baseline_logreg" in report
    # Застереження про різні вибірки — обов'язкове, бо F11 мав інший win rate
    assert "ЗАСТЕРЕЖЕННЯ" in report
    assert "0.17%" in report, "треба згадати win rate тесту F11"


def test_verdict_flips_with_data(synthetic_data, monkeypatch):
    """Вердикт реально залежить від даних, а не захардкоджений.

    Якщо baseline виявиться гіршим за F11, текст має змінитись —
    інакше «висновок» був би декорацією.
    """
    # Робимо baseline СЛАБШИМ за F11 штучно
    weak = {
        "n_samples": 100,
        "n_features": 12,
        "win_rate": 0.5,
        "temporal_test_win_rate": 0.5,
        "baseline_constant": {"cv_pr_auc": 0.001, "temporal_pr_auc": 0.001,
                              "f1_score": 0.0},
        "baseline_logreg": {"cv_pr_auc": 0.002, "temporal_pr_auc": 0.002,
                            "f1_score": 0.0},
    }
    report = tb.compare_with_f11(weak)
    assert "ансамбль Б'Є baseline" in report
    assert "baseline Б'Є ансамбль" not in report

    strong = json.loads(json.dumps(weak))
    strong["baseline_constant"]["temporal_pr_auc"] = 0.5
    report2 = tb.compare_with_f11(strong)
    assert "baseline Б'Є ансамбль" in report2
    assert "ансамбль Б'Є baseline" not in report2


# ── Антикрихкість: саме pre-hoc, без витоку post-hoc ──────────────────


def test_baseline_uses_only_prehoc_features(synthetic_data):
    """Baseline навчається ЛИШЕ на `PREHOC_FEATURES` — як і вимагає план.

    Якщо в навчання потрапить post-hoc ознака (github, коміти, лайки),
    baseline отримає перевагу, якої не має на інференсі, — і порівняння
    з ансамблем стане нечесним (саме цей витік етап 30 знімав у scorer).
    """
    X, y = tb._load_prehoc_dataset()
    assert list(X.columns) == list(PREHOC_FEATURES), (
        f"baseline бачить інший набір ознак: {list(X.columns)}"
    )
    # Жодної post-hoc
    from config.features import POSTHOC_FEATURES

    assert not (set(X.columns) & set(POSTHOC_FEATURES))
    assert len(y) == len(X)


def test_prehoc_dataset_is_sorted_chronologically(monkeypatch):
    """Temporal split працює лише за умови хронологічного порядку.

    `get_training_data` повертає `ORDER BY scraped_at DESC` (новіші
    першими) — без реверсу тестова частина виявилась би СТАРІШОЮ за
    тренувальну, і «майбутнє» стало б минулим. Це і є тихий витік, який
    ламає будь-який temporal split.

    **Чому фейкові дані, а не реальні:** перша версія тесту викликала
    справжнє `get_training_data()`, і в CI він падав з
    `Catalog Error: Table with name features does not exist` — `data/` у
    `.gitignore`, тож виробничої БД там немає. Локально тест проходив:
    типовий «працює вдома». Тепер відтворюємо поведінку SQL самі —
    і тест стає точнішим (ми контролюємо початковий порядок).
    """
    import src.ml.feature_store as fs_mod

    n = 40
    # Свідомо НЕ відсортовано: новіші ПЕРШИМИ, як `ORDER BY scraped_at DESC`.
    # `scraped_at` спадний, а перша ознака = НУМЕРОВАНИЙ ЧАС (0 для
    # найстарішого) — тільки так вона може слугувати маркером хронології
    # після того, як `_load_prehoc_dataset` видалить `scraped_at`.
    times = pd.date_range("2026-12-31", periods=n, freq="h")[::-1]  # спадний
    time_rank = np.arange(n)[::-1]  # 0 = найдавніший
    first_col = list(PREHOC_FEATURES)[0]
    cols = {name: np.arange(n) for name in PREHOC_FEATURES}
    cols[first_col] = time_rank
    raw = pd.DataFrame({
        **cols,
        "is_winner": np.arange(n) % 2,
        "scraped_at": times,
    })

    monkeypatch.setattr(
        fs_mod.LightweightFeatureStore,
        "get_training_data",
        lambda self, limit=None: raw.copy(),
    )

    X, y = tb._load_prehoc_dataset()

    # Порядок має бути хронологічним (зростаючим), а не як у SQL (спадним)
    assert len(X) == len(y) == n
    assert list(X.columns) == list(PREHOC_FEATURES)
    # Маркер-ознака = нумерований час: 0 для найдавнішого, n-1 для нового
    ranks = X[first_col].tolist()
    assert ranks == sorted(ranks), (
        f"дані не відсортовано хронологічно: {ranks[:5]}... "
        "temporal split розділить минуле і майбутнє навпаки"
    )
    assert ranks[0] == 0 and ranks[-1] == n - 1


def test_constant_baseline_pr_auc_equals_prevalence(synthetic_data):
    """Константний PR-AUC = частота позитивів (класична властивість).

    Це і є «наївний поріг»: будь-яка модель, що не б'є prevalence,
    не вчиться ні на чому.
    """
    from sklearn.metrics import average_precision_score

    y_train = pd.Series([0, 0, 0, 1, 0, 0, 0, 0, 0, 1])  # 20%
    y_test = pd.Series([0, 0, 1, 0, 0, 0, 0, 0, 0, 0])   # 10%

    auc, rate = tb._constant_pr_auc(y_train, y_test)
    assert rate == pytest.approx(0.2)
    # Всі оцінки рівні -> average_precision = prevalence тесту
    expected = average_precision_score(y_test, [0.2] * len(y_test))
    assert auc == pytest.approx(expected)
    assert auc == pytest.approx(0.1)
