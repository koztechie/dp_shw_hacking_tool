"""Чесний baseline: ефективна частота + логістична регресія (етап 31 PLAN_64).

**Навіщо:** без baseline будь-яка цифра на кшталт «PR-AUC 0.92» нічого не
означає. Поріг, який треба бити, задає не сама модель, а **простий
наївний метод**: якщо логістична регресія на 12 pre-hoc ознаках б'є
ансамбль з Optuna і SMOTE — значить ансамбль не вчиться, а лише
запам'ятовує.

**F11 (виміряно 2026-07-04, `logs/bootstrap_10k.log`):** реальний ансамбль
дав **PR-AUC 0.0045** (champion 0.0056) на 2996 проєктах. Це ГІРШЕ за
випадковий базлайн.

⚠️ **Головна пастка цього порівняння — різні вибірки.** У тому лозі
тестова частина мала **win rate 0.17%** (1 позитив із 600), а частота
випадкового «передбачення» там = 0.0017, а не 0.07. Тобто цифри
0.0045 і 0.0017 — про ту саму вибірку, а 19% (поточні дані) — про іншу.
Пряме «19% > 0.45%» було б **не чесним порівнянням**.

Тому скрипт міряє ОБИДВІ оцінки на ОДНИХ ДАНИХ:

    cv_pr_auc      StratifiedKFold(5) — так само, як `train_xgboost`
                   пише `cv_pr_auc` у `metrics_history.jsonl`
    temporal_pr_auc останні 20% за часом як тест — так само, як
                   виміряно F11 (temporal split у `prepare_dataset`)

Лише `temporal_pr_auc` безпосередньо порівнянний з 0.0045.

Вихід: два рядки в `data/models/metrics_history.jsonl` з
`model="baseline_constant"` і `model="baseline_logreg"`.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.features import FEATURE_TARGET, PREHOC_FEATURES  # noqa: E402
# Етап 35, крок ②: data_hash / feature_set_version / split_strategy
from src.ml.champion import dataset_metadata  # noqa: E402
from config.settings import SETTINGS  # noqa: E402
from src.logger import logger  # noqa: E402

# Зафіксоване значення F11 (logs/bootstrap_10k.log, 2026-07-04).
# Порівнюємось ЛИШЕ з temporal_pr_auc, бо саме так воно було виміряне.
F11_ENSEMBLE_PR_AUC = 0.0045

# Частка «майбутніх» даних як тест — так само, як temporal split
# у `prepare_dataset` (останній fold TimeSeriesSplit).
TEMPORAL_TEST_FRACTION = 0.2


def _load_prehoc_dataset():
    """Завантажує дані, сортує в часі і лишає ЛИШЕ pre-hoc ознаки.

    Сортування за `scraped_at` ascending — обов'язкове: `get_training_data`
    повертає `ORDER BY scraped_at DESC` (новіші першими), а temporal split
    має бачити хронологію «минуле -> майбутнє». Без цього тестова частина
    виявилась би СТАРІШОЮ за тренувальну, і «майбутнє» стало б минулим.
    """
    from src.ml.feature_store import LightweightFeatureStore

    df = LightweightFeatureStore().get_training_data()
    if df.empty:
        raise ValueError("Датасет порожній — нема чого навчати")

    df = df.sort_values("scraped_at", ascending=True).reset_index(drop=True)
    df = df.drop(columns=["scraped_at"])

    # Ті самі перетворення, що й у `prepare_dataset_full`: без них
    # LogisticRegression падає на NaN і на bool-колонках.
    df = df.fillna(0)
    for col in df.select_dtypes(include="bool").columns:
        df[col] = df[col].astype(int)

    missing = [c for c in PREHOC_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"У даних немає PREHOC-ознак: {missing}")

    X = df[list(PREHOC_FEATURES)]
    y = df[FEATURE_TARGET].astype(int)
    return X, y


def _constant_pr_auc(y_train, y_test):
    """PR-AUC константного прогнозу = частота позитивів у тесті.

    Коли всі оцінки рівні, `average_precision` вирішується саме
    частотою: ранг єдиного позитиву серед рівних не визначений, і
    sklearn повертає prevalence. Це і є «наївний поріг»: будь-яка
    модель, що не б'є його, не вчиться ні на чому.
    """
    from sklearn.metrics import average_precision_score

    rate = float(y_train.mean())
    return average_precision_score(y_test, [rate] * len(y_test)), rate


def _logreg_pr_auc(X_train, y_train, X_test, y_test, return_proba=False):
    """Логістична регресія — найпростіша модель, яка вміє ваги ознак.

    `return_proba=True` потрібен, щоб ОДНЕ навчання дало і PR-AUC, і F1:
    без цього фолд навчав би класифікатор двічі, а це марні витрати і
    ризик розходження між двома «тими самими» моделями.
    """
    import warnings

    import warnings

    import numpy as np

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score

    with warnings.catch_warnings():
        # lbfgs не любить max_iter без збігу; попередження про convergence
        # тут не є результатом вимірювання, а лише шумом у лозі.
        warnings.simplefilter("ignore")
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_train, y_train)
        proba = clf.predict_proba(X_test)[:, 1]

    auc = average_precision_score(y_test, proba)
    return (auc, proba) if return_proba else auc


def _f1_at_05(y_test, proba=None, constant_rate=None):
    """F1 при порозі 0.5 — чесний, без підбору порогу на тесті.

    Для константного прогнозу (rate ≈ 0.19 < 0.5) поріг 0.5 дає
    «ніколи позитив» -> F1 = 0. Це НЕ помилка вимірювання, а властивість:
    константний метод взагалі не вміє класифікувати, він лише оцінює
    ймовірність. Саме тому головною метрикою є PR-AUC, а не F1.
    """
    import numpy as np

    from sklearn.metrics import f1_score

    if proba is None:
        preds = np.array([1 if constant_rate >= 0.5 else 0] * len(y_test))
    else:
        preds = (proba >= 0.5).astype(int)
    return f1_score(y_test, preds, zero_division=0)


def evaluate_baselines() -> dict:
    """Навчає обидва baseline і повертає їхні метрики (без запису в файл)."""
    import warnings

    import numpy as np

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    X, y = _load_prehoc_dataset()
    n = len(y)
    win_rate = float(y.mean())
    logger.info(
        f"📊 Baseline: {n} проєктів, {len(PREHOC_FEATURES)} pre-hoc ознак, "
        f"win rate {win_rate:.4f}"
    )

    # ── Оцінка A: StratifiedKFold(5) — так само, як train_xgboost ──────
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Brier на CV (out-of-fold) — етап 36. Потрібен, бо гейт чемпіона
    # порівнює Brier ЛИШЕ в межах того самого спліту
    # (`champion.BRIER_KEY_BY_METRIC`): `train_xgboost` вимірює його на
    # StratifiedKFold, тож і baseline мусить мати саме `brier_cv` —
    # інакше умова «Brier не гірший» пропускається, а гейт працює на
    # половині правил (без Brier).
    from sklearn.model_selection import cross_val_predict as _cv_predict

    def _oof_proba(model):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _cv_predict(model, X, y, cv=skf, method="predict_proba",
                               n_jobs=1)[:, 1]

    _rate_oof = np.array([float(y.iloc[tr].mean())
                          for tr, _ in skf.split(X, y)])
    # Рівень частоти для кожного фолда — використовуємо TRAIN-частоту
    # фолда, як і в `_constant_pr_auc` (константа не може «бачити» тест).
    _const_oof = np.empty(len(y), dtype=float)
    for tr, te in skf.split(X, y):
        _const_oof[te] = float(y.iloc[tr].mean())

    _logreg_oof = _oof_proba(
        LogisticRegression(max_iter=1000, random_state=42)
    )

    from sklearn.metrics import brier_score_loss as _brier

    brier_cv_const = float(_brier(y, _const_oof))
    brier_cv_logreg = float(_brier(y, _logreg_oof))

    cv_const, cv_logreg, cv_f1_const, cv_f1_logreg = [], [], [], []
    for train_idx, test_idx in skf.split(X, y):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

        c_auc, rate = _constant_pr_auc(y_tr, y_te)
        l_auc, l_proba = _logreg_pr_auc(X_tr, y_tr, X_te, y_te, return_proba=True)
        cv_const.append(c_auc)
        cv_logreg.append(l_auc)
        cv_f1_const.append(_f1_at_05(y_te, constant_rate=rate))
        cv_f1_logreg.append(_f1_at_05(y_te, proba=l_proba))

    # ── Оцінка B: temporal split — так само, як виміряно F11 ───────────
    split_at = int(n * (1 - TEMPORAL_TEST_FRACTION))
    X_tr, X_te = X.iloc[:split_at], X.iloc[split_at:]
    y_tr, y_te = y.iloc[:split_at], y.iloc[split_at:]

    t_const, rate_t = _constant_pr_auc(y_tr, y_te)
    t_logreg, logreg_proba = _logreg_pr_auc(X_tr, y_tr, X_te, y_te,
                                            return_proba=True)

    # Brier (етап 35): гейт чемпіона вимагає «Brier не гірший», тож він
    # має бути в baseline-рядках. Без нього умова мовчки не
    # застосовувалась би — а це означало б гейт з половиною правил.
    from sklearn.metrics import brier_score_loss

    brier_const = float(brier_score_loss(y_te, [rate_t] * len(y_te)))
    brier_logreg = float(brier_score_loss(y_te, logreg_proba))

    results = {
        "n_samples": n,
        "n_features": len(PREHOC_FEATURES),
        "win_rate": round(win_rate, 4),
        "temporal_test_win_rate": round(float(y_te.mean()), 4),
        "baseline_constant": {
            "cv_pr_auc": round(float(sum(cv_const) / len(cv_const)), 4),
            "temporal_pr_auc": round(float(t_const), 4),
            "f1_score": round(float(sum(cv_f1_const) / len(cv_f1_const)), 4),
            # Етап 35: Brier на тому самому temporal тесті, що й
            # temporal_pr_auc — гейт порівнює саме його.
            "brier": round(brier_const, 4),
            # Етап 36: Brier на CV (out-of-fold) — для `train_xgboost`
            "brier_cv": round(brier_cv_const, 4),
        },
        "baseline_logreg": {
            "cv_pr_auc": round(float(sum(cv_logreg) / len(cv_logreg)), 4),
            "temporal_pr_auc": round(float(t_logreg), 4),
            "f1_score": round(float(sum(cv_f1_logreg) / len(cv_f1_logreg)), 4),
            "brier": round(brier_logreg, 4),
            "brier_cv": round(brier_cv_logreg, 4),
        },
        # Етап 35, крок ②: метадані для відтворюваності запису
        "_metadata": dataset_metadata(X, y, "temporal_80_20"),
    }
    return results


def write_metrics(results: dict) -> Path:
    """Додає два baseline-рядки в `metrics_history.jsonl`.

    Формат — ТОЙ САМИЙ, що й у `train_xgboost.py` (`cv_pr_auc`,
    `f1_score`, `data_samples`), плюс `temporal_pr_auc` для звірки з F11.
    """
    models_dir = Path(SETTINGS.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = models_dir / "metrics_history.jsonl"

    # Метадані датасету — ОДИН раз на запис (етап 35, крок ②)
    meta = results.get("_metadata", {})

    rows = []
    for name in ("baseline_constant", "baseline_logreg"):
        m = results[name]
        rows.append({
            "timestamp": datetime.now().isoformat(),
            "model": name,
            "cv_pr_auc": m["cv_pr_auc"],
            "temporal_pr_auc": m["temporal_pr_auc"],
            "f1_score": m["f1_score"],
            "brier": m["brier"],
            "brier_cv": m["brier_cv"],
            "data_samples": results["n_samples"],
            "n_prehoc_features": results["n_features"],
            "win_rate": results["win_rate"],
            # Етап 35, крок ② — щоб запис був відтворюваним
            "data_hash": meta.get("data_hash"),
            "feature_set_version": meta.get("feature_set_version"),
            "split_strategy": meta.get("split_strategy"),
        })

    with open(metrics_file, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    logger.info(f"📈 Записано {len(rows)} baseline-рядків у {metrics_file}")
    return metrics_file


def compare_with_f11(results: dict) -> str:
    """Формує ПИСЬМОВИЙ висновок: б'є baseline чи ні (приймання етапа).

    Порівняння — ЛИШЕ `temporal_pr_auc`, бо F11 (0.0045) виміряно саме
    temporal split'ом. `cv_pr_auc` не можна звіряти з 0.0045 напряму:
    StratifiedKFold і temporal split дають різні тестові вибірки.
    """
    f11 = F11_ENSEMBLE_PR_AUC
    lines = []
    lines.append("=" * 72)
    lines.append("ВИСНОВОК ЕТАПА 31: baseline vs реальна модель (F11)")
    lines.append("=" * 72)
    lines.append(
        f"Дані: {results['n_samples']} проєктів, "
        f"{results['n_features']} pre-hoc ознак, "
        f"win rate {results['win_rate']:.4f}"
    )
    lines.append("")
    lines.append(f"{'':24s} {'cv PR-AUC':>10s} {'temporal PR-AUC':>17s} {'F1@0.5':>9s}")
    for name in ("baseline_constant", "baseline_logreg"):
        m = results[name]
        lines.append(
            f"{name:24s} {m['cv_pr_auc']:10.4f} {m['temporal_pr_auc']:17.4f} "
            f"{m['f1_score']:9.4f}"
        )
    lines.append(f"{'ансамбль (F11)':24s} {'—':>10s} {f11:17.4f} {'—':>9s}")
    lines.append("")

    const_t = results["baseline_constant"]["temporal_pr_auc"]
    logreg_t = results["baseline_logreg"]["temporal_pr_auc"]

    # Порівнюємо з тим самим типом вимірювання (temporal)
    beats_const = const_t > f11
    beats_logreg = logreg_t > f11

    lines.append(f"Частота позитивів (temporal тест): "
                 f"{results['temporal_test_win_rate']:.4f}")
    lines.append(f"F11 ансамбль: {f11:.4f}")
    lines.append("")
    lines.append(f"• baseline_constant б'є F11: {'ТАК' if beats_const else 'НІ'} "
                 f"({const_t:.4f} vs {f11:.4f})")
    lines.append(f"• baseline_logreg   б'є F11: {'ТАК' if beats_logreg else 'НІ'} "
                 f"({logreg_t:.4f} vs {f11:.4f})")
    lines.append("")

    if beats_const or beats_logreg:
        lines.append(
            "ВИСНОК: baseline Б'Є ансамбль. Це означає, що складна модель "
            "(Optuna + SMOTE + Stacking) НЕ додає цінності над простим "
            "методом — вона не вчиться на ознаках, а шумить. Рішення: "
            "переходити на baseline як робочу модель, або шукати причину "
            "в даних/ознаках, а не в архітектурі."
        )
    else:
        lines.append(
            "ВИСНОК: ансамбль Б'Є baseline. Прості методи поступаються — "
            "складність обґрунтована. АЛЕ: перевірити, наскільки велика "
            "перевага (мінімальна відчутна різниця ≈ 0.01 PR-AUC) і чи "
            "статистично вона значуща."
        )

    lines.append("")
    lines.append("⚠️ ЗАСТЕРЕЖЕННЯ ЩОДО ПОРІВНЯННЯ:")
    lines.append(
        f"  F11 (0.0045) виміряно 2026-07-04 на 2996 проєктах з win rate "
        f"тесту 0.17% (1 позитив із 600). Зараз інші дані "
        f"({results['n_samples']} проєктів, win rate {results['win_rate']:.4f})."
    )
    lines.append(
        "  Тому числа нижче — ЧЕСНЕ порівняння на ОДНИХ ДАНИХ, але саме "
        "значення 0.0045 слід читати як історичну точку відліку, а не як "
        "суперника на рівних умовах."
    )
    lines.append(
        "  Окремо: win rate тесту в F11 (0.17%) проти тренувального (7.05%) "
        "сам по собі показує, що temporal split потрапив у вибірку майже "
        "без позитивів — PR-AUC на 1 позитиві статистично нестабільний."
    )
    lines.append("=" * 72)

    return "\n".join(lines)


def main() -> int:
    results = evaluate_baselines()
    report = compare_with_f11(results)
    print(report)

    metrics_file = write_metrics(results)

    logger.info(f"✅ Baseline завершено; метрики: {metrics_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
