import hmac
import hashlib
import os
import json
from pathlib import Path
from datetime import datetime
from collections import Counter

import joblib
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import precision_recall_curve
import warnings

from sklearn.metrics import brier_score_loss
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline

from config.settings import SETTINGS
from src.logger import logger
from src.ml.experiment_tracker import log_experiment
from src.ml.prepare_dataset import prepare_dataset_full

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

def train_xgboost():
    logger.info("Початок підготовки даних для XGBoost (Full Dataset для CV)...")
    X, y = prepare_dataset_full()

    logger.info(f"Оригінальний баланс класів (Full): {Counter(y)}")

    # 1. МОДЕЛЬ ТА SMOTE
    smt = SMOTETomek(random_state=42, n_jobs=1)
    xgb_model = XGBClassifier(
        n_estimators=100,  # Зменшено для AMD A4
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=SETTINGS.cpu_cores,
        eval_metric="aucpr"
    )

    pipeline = ImbPipeline([('smote', smt), ('xgb', xgb_model)])

    logger.info("Проведення крос-валідації (Stratified 5-Fold) з SMOTE... Це може зайняти ~30-60 секунд.")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=skf, scoring='average_precision')
    
    logger.info(f"CV PR-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

    # Етап 35, крок ①: Brier з OUT-OF-FOLD прогнозів (той самий CV).
    # `cross_val_score` повертає лише оцінки — без прогнозів Brier було б
    # неможливо порахувати. На НАВЧАЛЬНИХ даних він завжди добрий (це
    # самообман), тому берімо саме out-of-fold.
    #
    # Імпорти — на рівні модуля (не всередині функції), щоб тести могли
    # їх підмінити: мокований SMOTETomek не вміє робити CV по-справжньому.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            oof_proba = cross_val_predict(pipeline, X, y, cv=skf,
                                          method="predict_proba",
                                          n_jobs=1)[:, 1]
        candidate_brier = float(brier_score_loss(y, oof_proba))
    except Exception as e:
        # Якщо out-of-fold недоступний (моки в тестах, брак пам'яті) —
        # НЕ припиняємо тренування, але чесно фіксуємо відсутність
        # метрики, а не підставляємо вигадане значення.
        logger.warning(f"Не вдалося порахувати out-of-fold Brier: {e}")
        candidate_brier = None
    logger.info(f"CV Brier (out-of-fold): {candidate_brier}")

    # 2. ТРЕНУВАННЯ ФІНАЛЬНОЇ МОДЕЛІ XGBOOST
    logger.info("Тренування фінальної моделі XGBoost на всіх даних...")
    try:
        X_res, y_res = smt.fit_resample(X, y)
        logger.info(f"Новий баланс класів після SMOTETomek: {Counter(y_res)}")
    except Exception as e:
        logger.error(f"SMOTETomek не вдався: {e}. Використовуємо оригінальні дані.")
        X_res, y_res = X, y

    xgb_model.fit(X_res, y_res)
    logger.info("Тренування завершено.")

    # 3. THRESHOLD TUNING ТА ОЦІНКА НА TRAIN (ТАК ЯК TEST БІЛЬШЕ НЕМАЄ)
    # Зверніть увагу: ми використовуємо прогнози на X_res лише для знаходження найкращого порогу (для production)
    y_prob = xgb_model.predict_proba(X_res)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_res, y_prob)
    
    f1_scores = np.divide(
        2 * (precisions * recalls),
        (precisions + recalls),
        out=np.zeros_like(precisions),
        where=(precisions + recalls) != 0
    )
    
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_f1 = f1_scores[best_idx]

    logger.info(f"Оптимальний поріг класифікації: {best_threshold:.4f} (F1: {best_f1:.4f})")

    pr_auc = cv_scores.mean()  # Використовуємо CV PR-AUC як головну оцінку
    print(f"🌟 Очікувана точність моделі (CV PR-AUC): {pr_auc * 100:.0f}% (середня). Бажано >50%.")
    
    # --- EXPERIMENT TRACKING ---
    params = {
        "n_estimators": 250, "max_depth": 5, "learning_rate": 0.05, 
        "subsample": 0.8, "colsample_bytree": 0.8, "eval_metric": "aucpr"
    }
    metrics = {
        "pr_auc": round(float(pr_auc), 4),
        "f1_score": round(float(best_f1), 4),
        "best_threshold": round(float(best_threshold), 4)
    }
    # `log_experiment` викликається НИЖЧЕ, після `archive_model`: щоб
    # передати вже підписаний шлях (етап 35) і не створювати другу,
    # непідписану копію моделі в registry.
    print(f"Базовий Win Rate у вибірці: {y.mean():.4f}")

    # Зберігаємо модель
    models_dir = Path(SETTINGS.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "xgboost.pkl"
    joblib.dump(xgb_model, model_path)
    # Зберігаємо історію
    metrics_file = models_dir / "metrics_history.jsonl"
    
    # ── Етап 35: гейт чемпіона ─────────────────────────────────────────
    #
    # БУЛО: `champion_pr_auc` читався з ОСТАННЬОГО рядка metrics_history.
    # Після етапів 31/33 останнім став `logreg_prehoc`, який не має
    # `cv_pr_auc` -> 0.0 -> БУДЬ-ЯКА модель «била чемпіона» («лідер-нуль»).
    # Тепер порівняння — з baseline (`model="baseline_*"`), і без baseline
    # гейт ВІДМОВЛЯЄТЬСЯ приймати рішення.
    from src.ml.champion import (
        archive_model,
        dataset_metadata,
        decide_champion,
        maybe_promote,
        read_baselines,
    )

    baselines = read_baselines(metrics_file)
    # `brier_cv`, а не `brier`: виміряно на StratifiedKFold, як і
    # `cv_pr_auc` (див. BRIER_KEY_BY_METRIC) — інакше гейт порівняв би
    # CV-Brier з темпоральним Brier baseline.
    candidate_metrics = {"pr_auc": float(pr_auc), "brier_cv": candidate_brier}
    decision = decide_champion(candidate_metrics, baselines)
    meta = dataset_metadata(X, y, "stratified_kfold_5")

    # Запис нових метрик у JSONL — з метаданими (крок ②) і з рішенням
    # гейту, щоб історія пояснювала, чому модель стала чемпіоном.
    history_metrics = {
        "timestamp": datetime.now().isoformat(),
        "model": "xgboost_smotetomek",
        "cv_pr_auc": float(pr_auc),
        "brier_cv": None if candidate_brier is None else float(candidate_brier),
        "f1_score": float(best_f1),
        "data_samples": int(len(y)),
        **meta,
        "champion_decision": decision["reason"],
        "champion_promoted": decision["promote"],
        "gate_details": decision["details"],
    }
    with open(metrics_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(history_metrics, ensure_ascii=False) + "\n")

    # Архів КОЖНОЇ оціненої моделі (крок ④): відкат має мати до чого
    # відкотитись, а за суворого гейту промоцій може бути мало. Обмежено
    # REGISTRY_MAX_MODELS, тому архів не роздуватиме data/.
    archived = archive_model(
        models_dir, xgb_model, list(X.columns),
        metrics={"cv_pr_auc": float(pr_auc), "brier": candidate_brier,
                 "f1_score": float(best_f1), **meta},
        tag="xgboost_smotetomek",
    )

    # ③ Етап 36: коже тренування пише рядок «гіпотеза -> результат».
    # Гіпотеза — НЕ параметри, а те, що намагаємось довести.
    log_experiment(
        "XGBoost_SMOTETomek", params, metrics,
        hypothesis="SMOTETomek + XGBoost (CV) б'є baseline: "
                   "PR-AUC >= baseline + 0.02 і Brier не гірший",
        model_path=archived,
    )

    # Запис у best_model — у `champion.maybe_promote`: правило приймання
    # НЕ має бути розкиданим по двох тренерах (до етапа 35 воно було
    # саме таким, і в обох місцях містило «лідер-нуль»). Тепер — одне
    # тестоване місце, яке відмовляється записувати, якщо гейт не пройшов.
    promoted = maybe_promote(
        models_dir, xgb_model, list(X.columns), decision,
        metrics={"cv_pr_auc": float(pr_auc), "brier_cv": candidate_brier, **meta},
    )

    if promoted:
        d = decision["details"]
        logger.info(
            f"🏆 CHALLENGER ПЕРЕМІГ! PR-AUC {d['candidate_pr_auc']:.4f} >= "
            f"{d['baseline_model']} {d['baseline_pr_auc']:.4f} + "
            f"{d['min_improvement']} = {d['required_pr_auc']:.4f}"
        )
        logger.info("✅ Найдосконалішу модель успішно збережено як Champion.")
    else:
        logger.info(
            f"🛡️ CHAMPION ЗАХИСТИВ ТИТУЛ! Рішення гейту: "
            f"{decision['reason']} — {decision['details']}"
        )
        logger.info(
            "Нову модель збережено лише в registry (xgboost.pkl лишився "
            "для діагностики). Продакшен продовжує використовувати стару."
        )

if __name__ == "__main__":
    train_xgboost()
