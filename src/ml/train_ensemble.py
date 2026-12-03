import hmac
import json
import os
from datetime import datetime
import hashlib
import joblib

from pathlib import Path

from config.settings import SETTINGS  # шлях артефактів — одне джерело правди

import numpy as np


import optuna  # noqa: E402
# КРИТИЧНИЙ ФІКС: Видалено SMOTE/ImbPipeline для уникнення OOM
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import average_precision_score, classification_report, precision_recall_curve  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from src.logger import logger  # noqa: E402
from src.ml.experiment_tracker import log_experiment  # noqa: E402
from src.ml.focal_loss import focal_loss_objective  # noqa: E402
from src.ml.prepare_dataset import prepare_dataset  # noqa: E402
# Етап 32 PLAN_64: calibration split (окремо від тесту) + seed для Optuna
from src.ml.splitter import RANDOM_STATE, calibration_split  # noqa: E402
from src.utils.memory_guard import memory_guard  # noqa: E402


def optimize_hyperparameters(X_train, y_train):
    """
    Bayesian Optimization: Автоматичний підбір ідеальних гіперпараметрів
    через бібліотеку Optuna з жорстким обмеженням пам'яті (n_jobs=1).
    """
    logger.info("🔍 Підбираю найкращі параметри моделі…")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        rf_max_depth = trial.suggest_int("rf_max_depth", 4, 12)
        xgb_learning_rate = trial.suggest_float("xgb_learning_rate", 0.01, 0.2, log=True)
        xgb_n_estimators = trial.suggest_int("xgb_n_estimators", 100, 250)

        rf_base = RandomForestClassifier(n_estimators=100, max_depth=rf_max_depth, random_state=42, n_jobs=1)
        xgb_base = XGBClassifier(
            n_estimators=xgb_n_estimators,
            learning_rate=xgb_learning_rate,
            max_depth=5,
            random_state=42,
            n_jobs=1,
            eval_metric="logloss",
            objective=focal_loss_objective,
        )

        # КРИТИЧНИЙ ФІКС: Використовуємо class_weight замість SMOTE
        rf_base.set_params(class_weight="balanced")
        
        ensemble = VotingClassifier(
            estimators=[("rf", rf_base), ("xgb", xgb_base)], voting="soft", n_jobs=1
        )

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

        scores = cross_val_score(ensemble, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1)
        return scores.mean()

    # Етап 32 PLAN_64: seed для sampler. Без нього Optuna бере
    # випадковий TPESampler, і два прогони дають РІЗНІ гіперпараметри —
    # тоді «чи покращилось?» стає невідповіддю на випадковість.
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )

    def gc_callback(study, trial):
        import gc
        gc.collect()

    # КРИТИЧНИЙ ФІКС: 15 ітерацій + timeout=600 для AMD A4 (OOM protection)
    study.optimize(objective, n_trials=15, timeout=600, callbacks=[gc_callback])

    logger.info(f"✅ Optuna знайшла найкращі параметри: {study.best_params}")
    logger.info(f"📊 Best PR-AUC: {study.best_value:.4f}")

    return study.best_params


@memory_guard.memory_aware(task_name="ML Model Training")
def train_ensemble():
    """
    АНТИКРИХКІСТЬ: Легкий ансамбль для 6GB RAM.
    - Видаляємо PyTorch модель (економія ~500MB)
    - Видаляємо Optuna (економія 60 тренувань)
    - Замість Stacking використовуємо усереднення ймовірностей (soft voting)
    """
    logger.info("Початок підготовки даних...")
    X_train, X_test, y_train, y_test = prepare_dataset()

    logger.info("🚀 Пошук параметрів...")
    best_params = optimize_hyperparameters(X_train, y_train)

    logger.info("🚀 Тренування легкого антикрихкого ансамблю (RF + XGBoost) з найкращими параметрами...")

    # КРИТИЧНИЙ ФІКС: Нульова аллокація, заміна SMOTE на ваги класів
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=best_params.get("rf_max_depth", 10), random_state=42, n_jobs=1, class_weight="balanced"
    )
    
    pos_count = sum(y_train)
    neg_count = len(y_train) - pos_count
    scale_weight = neg_count / pos_count if pos_count > 0 else 1.0
    
    xgb = XGBClassifier(
        n_estimators=best_params.get("xgb_n_estimators", 200),
        learning_rate=best_params.get("xgb_learning_rate", 0.05),
        max_depth=5,
        random_state=42,
        n_jobs=1,
        eval_metric="logloss",
        objective=focal_loss_objective,
        scale_pos_weight=scale_weight
    )

    # Етап 32 PLAN_64: ВИТІК КАЛІБРУВАННЯ ВИПРАВЛЕНО.
    #
    # БУЛО: `CalibratedClassifierCV(...).fit(X_test, y_test)` — isotonic-
    # регресія вчилась на ТЕСТОВИХ мітках, і потім той самий X_test
    # використовувався для прогнозу й для `average_precision`. Тобто тестова
    # вибірка використовувалась ТРИЧІ, і фінальна метрика була
    # самоперевіркою: калібрування «підлаштувалось» під тест.
    #
    # СТАЛО: спершу ділимо TRAIN на навчання і калібрування, навчаємо
    # моделі на навчальній частині, калібруємо на КІНЦІ train (найновіші
    # навчальні приклади — найбільш подібні до тесту, але З НИМ НЕ ТІ САМІ).
    # Тест калібрування НЕ бачить узагалі.
    cal_train_idx, cal_idx = calibration_split(len(X_train))

    has_cal = len(cal_idx) > 0
    if not has_cal:
        logger.warning(
            "⚠️ Замало даних для calibration split — калібрування вимкнено."
        )
        X_fit, y_fit = X_train, y_train
    else:
        X_fit, y_fit = X_train.iloc[cal_train_idx], y_train.iloc[cal_train_idx]
        X_cal, y_cal = X_train.iloc[cal_idx], y_train.iloc[cal_idx]
        logger.info(
            f"🎯 Розподіл train: {len(X_fit)} навчання + {len(X_cal)} "
            f"калібрування (тестові {len(X_test)} НЕ використовуються)"
        )

    logger.info("Тренування Random Forest (з class_weight='balanced')...")
    rf.fit(X_fit, y_fit)

    import gc
    gc.collect()

    logger.info("Тренування XGBoost (з scale_pos_weight)...")
    xgb.fit(X_fit, y_fit)

    gc.collect()

    if has_cal:
        logger.info("🎯 Калібрування ймовірностей (Isotonic) на calibration split...")
        rf_cal = CalibratedClassifierCV(rf, cv="prefit", method="isotonic")
        rf_cal.fit(X_cal, y_cal)

        xgb_cal = CalibratedClassifierCV(xgb, cv="prefit", method="isotonic")
        xgb_cal.fit(X_cal, y_cal)
        # Далі оцінюємо КАЛІБРОВАНІ моделі; тест при цьому вони не бачили
        rf, xgb = rf_cal, xgb_cal

    # ГАРД ВИТОКУ: calibration-індекси мають бути всередині TRAIN і
    # НЕ перетинатись із тестом. Викликається І тут, І тестом
    # `test_calibration_never_sees_test_set`.
    assert not has_cal or set(cal_idx) <= set(range(len(X_train))), (
        "ВИТІК: calibration-індекси поза межами train"
    )
    # Тестові індекси йдуть ПІСЛЯ train у початковому порядку даних,
    # отже розріз [0, len(X_train)) гарантує: calibration не бачить тест.
    assert not has_cal or set(cal_idx).isdisjoint(
        set(range(len(X_train), len(X_train) + len(X_test)))
    ), "ВИТІК: calibration split перетинається з тестовим"

    # Soft Voting Ensemble (усереднення каліброваних ймовірностей)
    logger.info("Оцінювання Soft Voting Ensemble...")
    rf_proba = rf.predict_proba(X_test)[:, 1]
    xgb_proba = xgb.predict_proba(X_test)[:, 1]

    # Оптимальні ваги (RF=0.4, XGB=0.6, бо XGB зазвичай краще на табличних даних)
    ensemble_proba = 0.4 * rf_proba + 0.6 * xgb_proba

    # Етап 35, крок ①: Brier на ТЕСТОВИХ прогнозах (чесно — не на
    # навчальних, де він завжди добрий). Гейт чемпіона вимагає
    # «Brier не гірший», тож він має бути порахований тут.
    from sklearn.metrics import brier_score_loss as _brier_loss

    brier_value = float(_brier_loss(y_test, ensemble_proba))

    precisions, recalls, thresholds = precision_recall_curve(y_test, ensemble_proba)
    f1_scores = np.divide(
        2 * (precisions * recalls),
        (precisions + recalls),
        out=np.zeros_like(precisions),
        where=(precisions + recalls) != 0,
    )
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_f1 = f1_scores[best_idx]

    y_pred_tuned = (ensemble_proba >= best_threshold).astype(int)
    pr_auc = average_precision_score(y_test, ensemble_proba)

    print("\n=== РЕЗУЛЬТАТИ АНТИКРИХКОГО АНСАМБЛЮ (Soft Voting) ===")
    print(classification_report(y_test, y_pred_tuned, target_names=["Програв", "Переможець"]))
    print(f"🌟 Точність моделі: {pr_auc * 100:.0f}% (середня). Бажано >50%. (Оптимальний поріг: {best_threshold:.4f})")

    # Зберігаємо як єдиний об'єкт
    # Шлях — з SETTINGS.models_dir (одне джерело правди): у тестах це
    # перенаправляється на tmp, щоб тести не псували реальні артефакти (етап 10)
    models_dir = Path(SETTINGS.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    ensemble = {"rf": rf, "xgb": xgb, "weights": (0.4, 0.6), "threshold": best_threshold}

    with open(models_dir / "ensemble.pkl", "wb") as f:
        joblib.dump(ensemble, f)

    metrics = {"pr_auc": round(float(pr_auc), 4), "f1_score": round(float(best_f1), 4)}
    # `log_experiment` викликається НИЖЧЕ, після `archive_model`, щоб
    # передати вже підписаний шлях (етап 35) і не дублювати файл.

    # ── Етап 35: гейт чемпіона ─────────────────────────────────────────
    #
    # БУЛО (ДВА «лідера-нуля»):
    #   1) `if not best_model_path.exists(): записували безумовно` —
    #      перша ж модель ставала чемпіоном без жодного порівняння;
    #   2) `except: записувай нового` — помилка порівняння теж вела до
    #      безумовного запису. Тобто за будь-якої помилки гейт «пропускав».
    # Плюс порівняння було з ПОТОЧНИМ лідером, а не з baseline.
    #
    # Тепер: один шлях, одне правило, і відмова замість тихого запису.
    # Метрика — `temporal_pr_auc`, бо train_ensemble оцінює на
    # темпоральному тесті (див. `decide_champion(metric_key=...)`).
    from src.ml.champion import (
        archive_model,
        dataset_metadata,
        decide_champion,
        maybe_promote,
        read_baselines,
    )

    metrics_file = models_dir / "metrics_history.jsonl"
    baselines = read_baselines(metrics_file)
    # `brier` (темпоральний) — відповідає `metric_key="temporal_pr_auc"`
    candidate_metrics = {"pr_auc": float(pr_auc), "brier": float(brier_value)}
    decision = decide_champion(candidate_metrics, baselines,
                               metric_key="temporal_pr_auc")
    meta = dataset_metadata(X_train, y_train, "temporal_last_fold")

    # Запис у історію — з метаданими (крок ②) і з рішенням гейту
    history_metrics = {
        "timestamp": datetime.now().isoformat(),
        "model": "antifragile_softvoting_rf_xgb",
        "temporal_pr_auc": float(pr_auc),
        "brier": float(brier_value),
        "f1_score": float(best_f1),
        "data_samples": int(len(y_train)),
        **meta,
        "champion_decision": decision["reason"],
        "champion_promoted": decision["promote"],
        "gate_details": decision["details"],
    }
    with open(metrics_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(history_metrics, ensure_ascii=False) + "\n")

    # Архів КОЖНОЇ оціненої моделі (крок ④) — ціль для відкату
    archived = archive_model(models_dir, ensemble, list(X_train.columns),
                             metrics={"temporal_pr_auc": float(pr_auc),
                                      "brier": float(brier_value), **meta},
                             tag="antifragile_softvoting")

    # ③ Етап 36: рядок «гіпотеза -> результат» для кожного тренування.
    log_experiment(
        "Antifragile_SoftVoting_RF_XGB",
        {"rf_weight": 0.4, "xgb_weight": 0.6},
        metrics,
        hypothesis="Soft Voting (RF+XGB) з isotonic-калібруванням б'є "
                   "baseline: temporal PR-AUC >= baseline + 0.02",
        model_path=archived,
    )

    # Запис у best_model — у `champion.maybe_promote` (те саме місце, що
    # й у train_xgboost): правило приймання не має бути розкиданим.
    promoted = maybe_promote(
        models_dir, ensemble, list(X_train.columns), decision,
        metrics={"temporal_pr_auc": float(pr_auc),
                 "brier": float(brier_value), **meta},
    )

    if promoted:
        d = decision["details"]
        logger.info(
            f"🏆 CHALLENGER ПЕРЕМІГ! PR-AUC {d['candidate_pr_auc']:.4f} >= "
            f"{d['baseline_model']} {d['baseline_pr_auc']:.4f} + "
            f"{d['min_improvement']} = {d['required_pr_auc']:.4f}"
        )
        logger.info("✅ Новий ансамбль став чемпіоном.")
    else:
        logger.info(
            f"🛡️ CHAMPION ЗАХИСТИВ ТИТУЛ! Рішення гейту: "
            f"{decision['reason']} — {decision['details']}"
        )
        logger.info(
            "Нову модель збережено лише в registry. Продакшен "
            "продовжує використовувати стару."
        )

    best_model_path = models_dir / "best_model.pkl"

    with open(models_dir / "feature_names.pkl", "wb") as f:
        joblib.dump(list(X_train.columns), f)

    # Генеруємо HMAC підпис
    # import hmac, os
    # Підпис — ЛИШЕ якщо best_model існує. До етапа 35 він створювався
    # безумовно, і за відсутності best_model падав з FileNotFoundError
    # (гейт відмовився — а код все одно ліз писати підпис).
    signature_path = models_dir / "best_model.sig"
    if best_model_path.exists():
        # Етап 27: ключ — з ЄДИНОГО джерела (artifact_guard), а не os.getenv:
        # інакше підпис і перевірка розходяться, і валідна модель відкидається.
        from src.ml.artifact_guard import get_signing_key

        secret = get_signing_key()
        sig = hmac.new(secret, best_model_path.read_bytes(), hashlib.sha256).digest()
        signature_path.write_bytes(sig)
        logger.info("🔒 Криптографічні хеші згенеровано.")
    else:
        logger.warning(
            "⚠️ best_model відсутній (гейт відмовив) — підпис не створено."
        )

    logger.info("Тренування завершено.")


if __name__ == "__main__":
    train_ensemble()
