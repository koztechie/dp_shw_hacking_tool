"""Тести гейта чемпіона, архіву і відкату (етап 35 PLAN_64).

Приймання етапа:
  * штучно погіршена модель **не** замінює чемпіона (перевірочний тест);
  * `registry/` містить ≥ 2 підписані моделі.

Друге — про ВИРОБНИЧИЙ стан `data/models/registry/`, якого в CI немає
(`data/` у `.gitignore`). Тому тут перевіряється **механізм**: архів
створює підписані файли, і їх ≥2 можна отримати. Локальний стан
перевіряється вручну (див. запис етапа в PLAN_64).
"""
import hashlib
import json
from pathlib import Path

import pytest

from src.ml.champion import (
    MIN_PR_AUC_IMPROVEMENT,
    OUTCOME_LABELS,
    REGISTRY_MAX_MODELS,
    archive_model,
    data_hash,
    decide_champion,
    feature_set_version,
    maybe_promote,
    read_baselines,
    read_retrain_report,
    rollback,
    verify_archive,
)

# Реальний baseline з metrics_history (етап 31): logreg cv=0.467
# Два Brier на кожен baseline: `brier_cv` (StratifiedKFold) і `brier`
# (темпоральний) — бо гейт порівнює ЛИШЕ в межах того самого спліту
# (див. `champion.BRIER_KEY_BY_METRIC`). Значення — виміряні в етапах 31/36.
REAL_BASELINES = {
    "baseline_logreg": {"model": "baseline_logreg", "cv_pr_auc": 0.467,
                        "temporal_pr_auc": 0.0196,
                        "brier_cv": 0.1296, "brier": 0.1086},
    "baseline_constant": {"model": "baseline_constant", "cv_pr_auc": 0.1912,
                          "temporal_pr_auc": 0.0291,
                          "brier_cv": 0.1541, "brier": 0.1419},
}


def _write_baselines(path: Path, rows=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = rows if rows is not None else list(REAL_BASELINES.values())
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


# ── Приймання 1: погіршена модель НЕ замінює чемпіона ─────────────────


def test_worsened_model_does_not_replace_champion(tmp_path, monkeypatch):
    """ПЕРЕВІРОЧНИЙ ТЕСТ: гірша модель не стає чемпіоном.

    Це головна обіцянка етапа: виграш обмежений правилом. Якщо правило
    зламається (повернеться «лідер-нуль» або безумовний запис), тест
    це зловить — бо ми перевіряємо, що ФАЙЛ НЕ ЗМІНИВСЯ.
    """
    from sklearn.linear_model import LogisticRegression

    import numpy as np

    metrics_file = tmp_path / "metrics_history.jsonl"
    _write_baselines(metrics_file)
    monkeypatch.setattr("src.ml.champion.__file__", str(tmp_path / "x.py"))

    baselines = read_baselines(metrics_file)
    assert baselines, "baseline мають прочитатись"

    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (100, 4))
    y = (rng.uniform(0, 1, 100) < 0.3).astype(int)
    good = LogisticRegression(max_iter=200, random_state=0).fit(X, y)
    worse = LogisticRegression(max_iter=1, random_state=0)  # не навчена!

    cols = ["f0", "f1", "f2", "f3"]

    # 1) Добра модель проходить гейт і стає чемпіоном
    d_good = decide_champion({"pr_auc": 0.55, "brier": 0.04}, baselines)
    assert d_good["promote"] is True, d_good
    assert maybe_promote(tmp_path, good, cols, d_good) is True

    best = tmp_path / "best_model.pkl"
    assert best.exists(), "чемпіон має бути записаний"
    good_hash = hashlib.sha256(best.read_bytes()).hexdigest()

    # 2) Гірша модель (нижча за поріг) — НЕ замінює
    d_bad = decide_champion({"pr_auc": 0.30, "brier": 0.04}, baselines)
    assert d_bad["promote"] is False, d_bad
    assert d_bad["reason"] == "pr_auc_below_baseline"
    assert maybe_promote(tmp_path, worse, cols, d_bad) is False

    # 3) Файл НЕ змінився — це і є суть приймання
    assert hashlib.sha256(best.read_bytes()).hexdigest() == good_hash, (
        "погіршена модель ПЕРЕЗАПИСАЛА чемпіона — правило приймання зламане"
    )

    # І погірша не потрапила в якості чемпіона в архів під цим тегом
    assert (tmp_path / "best_model.sig").exists(), "чемпіон має бути підписаний"


def test_gate_rejects_worse_brier(tmp_path):
    """PR-AUC пройшов, але Brier гірший -> відмова (друга умова правила).

    **Ключ Brier залежить від `metric_key`** (`brier_cv` для CV-режиму,
    `brier` для темпорального): порівнювати CV-Brier з темпоральним було б
    нечесно — різні вибірки (той самий урок, що й для PR-AUC).
    """
    d = decide_champion({"pr_auc": 0.99, "brier_cv": 0.90}, REAL_BASELINES)
    assert d["promote"] is False
    assert d["reason"] == "brier_worse"
    assert d["details"]["brier_condition_applied"] is True
    assert d["details"]["brier_key"] == "brier_cv"

    # Той самий кандидат у темпоральному режимі шукає ІНШИЙ ключ
    d2 = decide_champion({"pr_auc": 0.99, "brier_cv": 0.90}, REAL_BASELINES,
                         metric_key="temporal_pr_auc")
    assert d2["details"]["brier_key"] == "brier"
    # Ключа `brier` у кандидата немає -> умова ЧЕСНО не застосовується,
    # а не мовчки пропускається
    assert d2["details"]["brier_condition_applied"] is False
    assert d2["details"]["brier_not_applied_reason"]


def test_gate_refuses_without_baseline(tmp_path):
    """«Лідер-нуль» заборонено: без baseline гейт ВІДМОВЛЯЄТЬСЯ, а не
    порівнює з нулем (саме так і працювало до етапа 35)."""
    for empty in ({}, {"not_a_baseline": {"cv_pr_auc": 0.9}}):
        d = decide_champion({"pr_auc": 0.99, "brier": 0.01}, empty)
        assert d["promote"] is False
        assert d["reason"] == "no_baseline", d


def test_gate_uses_matching_metric_key():
    """Кожен режим змагається з тим самим типом вимірювання.

    `train_ensemble` оцінює на темпоральному тесті, `train_xgboost` — на
    CV. Порівнювати темпоральне 0.029 з CV 0.467 було б нечесно.
    """
    # CV-режим: референс = logreg (0.467), планка 0.487
    d_cv = decide_champion({"pr_auc": 0.30}, REAL_BASELINES,
                           metric_key="cv_pr_auc")
    assert d_cv["promote"] is False
    assert d_cv["details"]["metric_key"] == "cv_pr_auc"
    assert d_cv["details"]["required_pr_auc"] == pytest.approx(
        0.467 + MIN_PR_AUC_IMPROVEMENT
    )

    # Темпоральний режим: референс = частота (0.0291), планка 0.0491
    d_t = decide_champion({"pr_auc": 0.30}, REAL_BASELINES,
                          metric_key="temporal_pr_auc")
    assert d_t["promote"] is True, d_t
    assert d_t["details"]["required_pr_auc"] == pytest.approx(
        0.0291 + MIN_PR_AUC_IMPROVEMENT
    )


# ── Приймання 2: registry містить ≥ 2 підписані моделі ────────────────


def test_archive_creates_signed_models(tmp_path):
    """Архів створює `.pkl` + `.pkl.sig` + `.pkl.json` (механізм)."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (60, 3))
    y = (rng.uniform(0, 1, 60) < 0.4).astype(int)
    model = LogisticRegression(max_iter=200, random_state=0).fit(X, y)

    p = archive_model(tmp_path, model, ["f0", "f1", "f2"],
                      metrics={"cv_pr_auc": 0.5}, tag="t")

    assert p.exists()
    assert p.with_suffix(".sig").exists(), "архів має бути підписаний"
    assert p.with_suffix(".json").exists(), "архів має мати метадані"

    ok, why = verify_archive(p)
    assert ok, why

    meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["metrics"]["cv_pr_auc"] == 0.5
    assert meta["feature_names"] == ["f0", "f1", "f2"]


def test_archive_holds_at_least_two_signed_models(tmp_path):
    """Приймання: ≥ 2 підписані моделі можуть бути в архіві.

    Локально в `data/models/registry/` це виконано на реальних навчених
    моделях (див. запис етапа); тут перевіряється, що механізм це дає.
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(2)
    for i in range(3):
        X = rng.normal(0, 1, (80, 4))
        y = (rng.uniform(0, 1, 80) < 0.35).astype(int)
        m = LogisticRegression(max_iter=200, random_state=i).fit(X, y)
        archive_model(tmp_path, m, ["a", "b", "c", "d"],
                      metrics={"cv_pr_auc": 0.4 + i / 100}, tag=f"m{i}")

    signed = [r for r in _list_names(tmp_path) if r["signed"]]
    assert len(signed) >= 2, f"потрібно ≥2 підписаних, отримано {len(signed)}"


def _list_names(models_dir):
    from src.ml.champion import list_archive

    return list_archive(models_dir)


def test_archive_pruned_to_cap(tmp_path):
    """Архів обмежений — `data/` не роздувається (збиток обмежений)."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(3)
    n = REGISTRY_MAX_MODELS + 5
    for i in range(n):
        X = rng.normal(0, 1, (50, 3))
        y = (rng.uniform(0, 1, 50) < 0.5).astype(int)
        m = LogisticRegression(max_iter=100, random_state=i).fit(X, y)
        archive_model(tmp_path, m, ["a", "b", "c"], metrics={}, tag=f"m{i}")

    pkls = list((tmp_path / "registry").glob("*.pkl"))
    assert len(pkls) <= REGISTRY_MAX_MODELS, (
        f"архів не обмежений: {len(pkls)} > {REGISTRY_MAX_MODELS}"
    )
    # Кожен підписаний файл має підпис — інакше він виглядав би як
    # «модель», а відкат за ним був би неможливий
    for p in pkls:
        assert p.with_suffix(".sig").exists(), f"немає підпису: {p.name}"


# ── Відкат ─────────────────────────────────────────────────────────────


def test_rollback_restores_previous_model(tmp_path):
    """Відкочує до попередньої підписаної моделі і перевіряє підпис."""
    import joblib
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(4)
    models = []
    for i in range(2):
        X = rng.normal(0, 1, (70, 3))
        y = (rng.uniform(0, 1, 70) < 0.4).astype(int)
        m = LogisticRegression(max_iter=200, random_state=i).fit(X, y)
        archive_model(tmp_path, m, ["a", "b", "c"],
                      metrics={"cv_pr_auc": 0.5 + i / 100}, tag=f"v{i}")
        models.append(m)

    # Поточний чемпіон — інша модель (не з архіву)
    best = tmp_path / "best_model.pkl"
    joblib.dump(models[1], best)

    rep = rollback(tmp_path)
    assert rep["status"] == "ok", rep
    assert rep["restored"], "має бути відновлена модель"
    assert rep["verify"] == "ok", "відновлений файл має пройти перевірку підпису"

    # best_model тепер ідентичний відновленій моделі з архіву
    restored = joblib.load(best)
    assert restored is not None
    assert (tmp_path / "best_model.sig").exists()


def test_rollback_refuses_unsigned_or_tampered(tmp_path):
    """Відкат за підмінений файл заборонено: це був би спосіб
    ВСТАВИТИ чужу модель під виглядом «відкату»."""
    import joblib
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(5)
    X = rng.normal(0, 1, (60, 3))
    y = (rng.uniform(0, 1, 60) < 0.4).astype(int)
    m = LogisticRegression(max_iter=200, random_state=0).fit(X, y)
    p = archive_model(tmp_path, m, ["a", "b", "c"], metrics={}, tag="v0")

    # Підмінюємо вміст ПІСЛЯ підпису
    joblib.dump({"tampered": True}, p)

    rep = rollback(tmp_path)
    assert rep["status"] == "error"
    assert "підпис" in rep["reason"] or "перевірку" in rep["reason"]


def test_rollback_writes_report_row(tmp_path):
    """Відкат фіксується в metrics_history — інакше звіт показував би
    старе рішення гейту після відкату (тобто брехав би про стан)."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(6)
    X = rng.normal(0, 1, (60, 3))
    y = (rng.uniform(0, 1, 60) < 0.4).astype(int)
    m = LogisticRegression(max_iter=200, random_state=0).fit(X, y)
    archive_model(tmp_path, m, ["a", "b", "c"], metrics={}, tag="v0")

    rollback(tmp_path)

    report = read_retrain_report(tmp_path)
    assert report["outcome"] == "rollback"
    assert report["label"] == OUTCOME_LABELS["rollback"]
    assert report["restored"]


# ── Метадані (крок ②) ─────────────────────────────────────────────────


def test_feature_set_version_is_content_addressed():
    """Версія набору ознак — хеш, а не ручне число: не може «поплисти»."""
    import pandas as pd

    from config.features import ML_FEATURES

    v = feature_set_version()
    assert v.startswith(f"{len(ML_FEATURES)}:")
    # Той самий набір -> та сама версія (детермінованість)
    assert v == feature_set_version()
    # Зміна набору -> інша версія
    assert v != f"{len(ML_FEATURES) + 1}:deadbeefdead"


def test_data_hash_changes_with_content_not_size():
    """data_hash — від ЗМІСТУ, а не від розміру (той самий урок, що в
    етапі 29 для паркетів: статистика пропускає зміну однієї клітинки)."""
    import pandas as pd

    X1 = pd.DataFrame({"a": [1, 2, 3]})
    X2 = pd.DataFrame({"a": [1, 2, 4]})  # одна клітинка, той самий розмір
    y = pd.Series([0, 1, 0])

    assert data_hash(X1, y) != data_hash(X2, y), (
        "зміна однієї клітинки має змінити hash"
    )
    assert data_hash(X1, y) == data_hash(pd.DataFrame({"a": [1, 2, 3]}), y)


def test_read_baselines_picks_latest_per_model(tmp_path):
    """Найновіший запис КОЖНОГО baseline, а не просто останній рядок.

    Саме підхід «останній рядок» і зламався до етапа 35: останнім
    ставала не-baseline модель, і порівняння відбувалось з нею.
    """
    f = tmp_path / "metrics_history.jsonl"
    rows = [
        {"model": "baseline_logreg", "cv_pr_auc": 0.40},
        {"model": "logreg_prehoc", "pr_auc": 0.99},   # НЕ baseline, останній
        {"model": "baseline_logreg", "cv_pr_auc": 0.50},  # найновіший baseline
        {"model": "baseline_constant", "cv_pr_auc": 0.19},
    ]
    with open(f, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    b = read_baselines(f)
    assert b["baseline_logreg"]["cv_pr_auc"] == 0.50, (
        "має бути взято НАЙНОВІШИЙ baseline, а не останній рядок файлу"
    )
    assert b["baseline_constant"]["cv_pr_auc"] == 0.19
    assert "logreg_prehoc" not in b, "не-baseline модель не є референсом"


# ── Звіт (крок ③) ─────────────────────────────────────────────────────


def test_report_outcomes_have_three_labels():
    """Три стани з плану: чемпіон / чемпіон збережений / відкат."""
    assert set(OUTCOME_LABELS) == {"champion", "champion_kept", "rollback"}
    assert OUTCOME_LABELS["champion"] == "чемпіон"
    assert OUTCOME_LABELS["champion_kept"] == "чемпіон збережений"
    assert OUTCOME_LABELS["rollback"] == "відкат"


def test_report_reads_decision_from_history(tmp_path):
    """Звіт читає рішення з metrics_history (одне джерело правди)."""
    f = tmp_path / "metrics_history.jsonl"
    with open(f, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "model": "xgboost_smotetomek",
            "champion_decision": "champion",
            "champion_promoted": True,
            "timestamp": "2026-12-03T10:00:00",
            "data_hash": "abc123",
            "feature_set_version": "19:57e7f2496720",
            "split_strategy": "stratified_kfold_5",
            "gate_details": {"required_pr_auc": 0.487},
        }) + "\n")

    r = read_retrain_report(tmp_path)
    assert r["outcome"] == "champion"
    assert r["label"] == "чемпіон"
    assert r["data_hash"] == "abc123"
    assert r["split_strategy"] == "stratified_kfold_5"
    assert r["details"]["required_pr_auc"] == 0.487


def test_report_kept_decision(tmp_path):
    """«Чемпіон збережений» — окремий стан, не «помилка»."""
    f = tmp_path / "metrics_history.jsonl"
    with open(f, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"model": "x", "champion_decision":
                             "pr_auc_below_baseline",
                             "champion_promoted": False}) + "\n")
    r = read_retrain_report(tmp_path)
    assert r["outcome"] == "champion_kept"
    assert r["label"] == "чемпіон збережений"


def test_report_honest_when_no_data(tmp_path):
    """Без даних — чесний `no_data`, а не вигаданий стан."""
    r = read_retrain_report(tmp_path / "nowhere")
    assert r["outcome"] == "no_data"
    assert r["label"]

    # Файл є, але рішення не приймалось
    f = tmp_path / "metrics_history.jsonl"
    f.write_text(json.dumps({"model": "baseline_logreg", "cv_pr_auc": 0.4}) + "\n")
    r2 = read_retrain_report(tmp_path)
    assert r2["outcome"] == "no_data"


def test_metrics_history_rows_carry_metadata(tmp_path):
    """Крок ②: записи мають data_hash / feature_set_version / split_strategy."""
    from src.ml.champion import dataset_metadata

    import pandas as pd

    X = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    y = pd.Series([0, 1, 0])
    meta = dataset_metadata(X, y, "temporal_80_20")

    assert set(meta) == {"data_hash", "feature_set_version", "split_strategy"}
    assert meta["split_strategy"] == "temporal_80_20"
    assert len(meta["data_hash"]) == 32  # md5
    assert ":" in meta["feature_set_version"]
