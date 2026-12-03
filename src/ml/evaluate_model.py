"""Метрики моделі з bootstrap CI + порівняння (етап 33 PLAN_64).

**Навіщо окремий модуль, а не «просто подивитись на число»:** хардкод
`0.92` у dashboard був не просто застарілим — він був **неправдою**:
активної моделі не існувало (етап 27), а UI показував «92%». Неправда в
UI = довіра, яку неможливо відновити. Тепер число приходить з того самого
файлу, що й `docs/MODEL_CARD.md`, — одне джерело правди.

Метрики (усі — на ОДНОМУ temporal split, що й у етапі 31):

    PR-AUC       PRIMARY: чутливий до незбалансованості (3% позитивів).
                 ROC-AUC на таких даних виглядає добре навіть для
                 випадковості, отже він не є головною метрикою.
    ROC-AUC      класична, для порівняння з літературою.
    Brier        якість калібрування: середньоквадратична помилка
                 ймовірності. Менше = краще (0 = ідеально).
    ECE          Expected Calibration Error: наскільки 0.7 справді = 70%.
                 Розбиття на 10 бінів за ймовірністю.
    recall@3     скільки з УСІХ позитивних потрапило в топ-3 прогнозів.
                 Обмежено згори `3 / n_positives` — саме тому це число
                 майже завжди мале, і воно НЕ має схожатися на 0.9.
    bootstrap    1000 реплікатів -> 95% CI для PR-AUC. Без CI одне число
                 нічого не означає: розкид на тесті з 30 позитивами
                 може бути ширшим за саму різницю між моделями.

Порівняння: з baseline (частота позитивів) і з попередньою моделлю
(F11 = 0.0045, зафіксовано в `logs/bootstrap_10k.log`).
"""
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import SETTINGS  # noqa: E402
# Етап 35, крок ②: data_hash / feature_set_version / split_strategy
from src.ml.champion import dataset_metadata  # noqa: E402
from src.logger import logger  # noqa: E402

# Зафіксоване значення F11 (logs/bootstrap_10k.log, 2026-07-04).
# Попередня модель — точка відліку для порівняння, а не суперник на
# рівних умовах (див. застереження в етапі 31).
F11_ENSEMBLE_PR_AUC = 0.0045

# Стільки реплікатів для 95% CI. 1000 — стандарт; менше дає нестабільний
# інтервал, більше марнує час (CI збігається після ~2000).
BOOTSTRAP_REPLICATES = 1000

# Кількість бінів для ECE. 10 — типовий вибір: більше бінів на малих
# тестах дає порожні біни і шум, менше — грубу оцінку.
ECE_BINS = 10

# Кількість ідей, які показує UI (етап 33: recall@3 саме тому @3)
TOP_K = 3

# ── Пороги чесності (етап 34 PLAN_64) ──────────────────────────────────
#
# Система не має ВИГАДУВАТИ впевненість, якої немає. Три пороги, за якими
# UI мусить сказати «даних замало», а не показати впевнений відсоток:
#
#   ECE поріг       0.10 — запропонований у плані. Вище = калібрування
#                       не відповідає реальності, і число «0.7» не означає
#                       70%.
#   MIN_POSITIVES   мінімум позитивів у тесті. Менше — PR-AUC/ECE
#                       статистично нестабільні (бутстрап дає широкий CI).
#   MAX_CI_RATIO    ширина 95% CI як частка точкової оцінки. Вище за
#                       поріг — інтервал завширший за саму оцінку, і
#                       «0.0194» без контексту вводить в оману.
CALIBRATION_ECE_THRESHOLD = 0.10
MIN_TEST_POSITIVES = 100
MAX_CI_WIDTH_RATIO = 0.50

# Методи калібрування для порівняння. `isotonic` — гнучкіший (моделює
# будь-яку монотонну залежність), `sigmoid` (Platt) — стабільніший на
# малих даних. Обидва вчаться на ОКРЕМОМУ спліті, не на тесті.
CALIBRATION_METHODS = ("isotonic", "sigmoid")


def expected_calibration_error(y_true, y_prob, n_bins: int = ECE_BINS) -> float:
    """ECE: середньозважене |accuracy - confidence| по бінах ймовірності.

    Ідеальна калібрування: якщо модель каже «0.7», то справді ~70% таких
    прикладів позитивні. ECE = 0 означає ідеальну калібрування.

    **Чому це окремо від Brier:** Brier карає і за неправильний прогноз, і
    за впевненість; ECE дивиться ЛИШЕ на «чи відповідає впевненість
    реальності». Модель може мати непоганий PR-AUC і жахливу
    калібрування — і тоді її «ймовірність 0.8» нічого не варта.
    """
    import numpy as np

    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(y_true) == 0:
        return 0.0

    # Рівномірні біни [0, 1); останній включає 1.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, edges[1:-1], right=False), 0, n_bins - 1)

    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        ece += (count / n) * abs(acc - conf)
    return float(ece)


def recall_at_k(y_true, y_prob, k: int = TOP_K) -> float:
    """Скільки з УСІХ позитивних потрапило в топ-`k` прогнозів.

    Класичний recall@k: `|top-k ∩ positives| / |positives|`.

    **Обмеження (свідоме):** максимум = `k / n_positives`. На тесті з 30
    позитивами recall@3 ≤ 0.1 — це НЕ ознака поганої моделі, а
    арифметика: трьома ідеями не можна покрити тридцять переможців.
    Саме тому це число порівнюється з тим самим recall@k інших моделей,
    а не з 1.0.
    """
    import numpy as np

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return 0.0
    top_k = np.argsort(-y_prob)[:k]
    return float(y_true[top_k].sum() / n_pos)


def bootstrap_pr_auc_ci(y_true, y_prob, n_replicates: int = BOOTSTRAP_REPLICATES,
                        seed: int = 42):
    """95% CI для PR-AUC бутстрапом (з вибіркою з поверненням).

    Без CI одне число PR-AUC нічого не означає: на тесті з малим числом
    позитивів розкид може бути ширшим за різницю між моделями — і тоді
    «0.0196 проти 0.0045» виявиться статистичною нісенітницею.

    Фіксований `seed` — щоб прогони були відтворюваними (етап 32, крок ④).
    """
    import numpy as np

    from sklearn.metrics import average_precision_score

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(y_true) < 2:
        return 0.0, 0.0

    rng = np.random.default_rng(seed)
    scores = np.empty(n_replicates, dtype=float)
    n = len(y_true)
    for i in range(n_replicates):
        b = rng.integers(0, n, size=n)
        # На деяких реплікатах може не виявитись жодного позитива —
        # тоді PR-AUC не визначений. Пропускаємо такі реплікати, а не
        # записуємо 0 (0 — це була б брехня: «модель нічого не вгадала»).
        if y_true[b].sum() == 0:
            scores[i] = np.nan
            continue
        scores[i] = average_precision_score(y_true[b], y_prob[b])

    valid = scores[~np.isnan(scores)]
    if len(valid) < n_replicates * 0.5:
        # Менше половини валідних реплікатів — інтервал не інформативний
        return 0.0, 0.0
    low, high = np.percentile(valid, [2.5, 97.5])
    return float(low), float(high)


def compare_calibration(X_fit, y_fit, X_cal, y_cal, X_te, y_te) -> dict:
    """Порівнює «без калібрування» vs isotonic vs Platt на ОКРЕМОМУ спліті.

    **Ключове правило:** метод обирається на `X_cal` (калибрувальна частина
    TRAIN), а оцінюється на `X_te` (тест). Обирати на тесті — витік
    (етап 32, крок ③): тоді «чи калібрування допомогло?» стає
    самоперевіркою.

    **Чому воно може ШКОДИТИ:** isotonic/Platt вчаться на частоті
    калібрувальної частини. Якщо win rate у часі коливається (у нас
    виміряно 13% → 63% → 3%), калібрування «запам'ятовує» частоту
    калібрувального вікна і на тесті дає ГІРШИЙ ECE, ніж взагалі без
    калібрування. Саме це і сталося виміряно — тому вибір методу
    автоматичний, а не «ізотонік бо краще».
    """
    import warnings

    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = LogisticRegression(max_iter=1000, random_state=42)
        base.fit(X_fit, y_fit)

        candidates = {}
        # Посилання: без калібрування — той самий базовий класифікатор
        candidates["none"] = expected_calibration_error(
            y_cal, base.predict_proba(X_cal)[:, 1]
        )
        for method in CALIBRATION_METHODS:
            cal = CalibratedClassifierCV(base, cv="prefit", method=method)
            cal.fit(X_cal, y_cal)
            candidates[method] = expected_calibration_error(
                y_cal, cal.predict_proba(X_cal)[:, 1]
            )

        # Обираємо найкращий на CALIBRATION (не на тесті!)
        best_name = min(candidates, key=candidates.get)

        # Оцінюємо обраного і базового на ТЕСТІ
        def _ece_on_test(name):
            if name == "none":
                p = base.predict_proba(X_te)[:, 1]
            else:
                cal = CalibratedClassifierCV(base, cv="prefit", method=name)
                cal.fit(X_cal, y_cal)
                p = cal.predict_proba(X_te)[:, 1]
            return expected_calibration_error(y_te, p)

        test_ece = {name: _ece_on_test(name) for name in candidates}

    return {
        "selected_on_calibration": best_name,
        "ece_on_calibration": {k: round(v, 4) for k, v in candidates.items()},
        "ece_on_test": {k: round(v, 4) for k, v in test_ece.items()},
        # Чесне рішення: якщо калібрування ГІРШЕ за «нічого» на тесті,
        # ми його НЕ застосовуємо — і показуємо це як обмеження.
        "applied": best_name if test_ece[best_name] < test_ece["none"] else "none",
        "improves_over_none": test_ece[best_name] < test_ece["none"],
    }


def evaluate_all() -> dict:
    """Навчає logreg на PREHOC і рахує всі метрики + bootstrap CI."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        f1_score,
        roc_auc_score,
    )

    from src.ml.splitter import assert_no_leak, group_temporal_split
    from src.ml.train_baseline import _load_prehoc_dataset

    X, y = _load_prehoc_dataset()

    # `hackathon_id` не входить у `_load_prehoc_dataset` (він лишає лише
    # PREHOC-ознаки), тож групування по хакатонах тут неможливе — це
    # СВІДОМО: метрики етапа 33 оцінюють ту саму вибірку, що й етап 31
    # (інакше «чи покращилось?» стало б невідповіддю на зміну розбиття).
    # Групований split застосовується в `prepare_dataset` для навчання.
    import numpy as np

    # Дані вже хронологічні (`_load_prehoc_dataset` сортує за scraped_at),
    # тому «час» = позиція в рядку. Кожен рядок — своя група: split
    # деградує до звичайного temporal, але гард `assert_no_leak` лишається
    # активним і доводить: перетину груп немає.
    ts = np.arange(len(X))
    groups = [f"row_{i}" for i in range(len(X))]
    train_idx, test_idx = group_temporal_split(groups, ts, test_fraction=0.2)
    assert_no_leak(groups, train_idx, test_idx)

    X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

    clf = LogisticRegression(max_iter=1000, random_state=42)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)[:, 1]

    # ── Метрики ────────────────────────────────────────────────────────
    pr_auc = float(average_precision_score(y_te, proba))
    roc_auc = float(roc_auc_score(y_te, proba))
    brier = float(brier_score_loss(y_te, proba))
    ece = expected_calibration_error(y_te, proba)
    r3 = recall_at_k(y_te, proba, TOP_K)
    # F1 при фіксованому порозі 0.5 — чесний, без підбору на тесті
    # (та сама дисципліна, що в етапі 31 для baseline)
    f1 = float(f1_score(y_te, (proba >= 0.5).astype(int), zero_division=0))
    ci_low, ci_high = bootstrap_pr_auc_ci(y_te, proba)

    # Baseline (частота позитивів) на ТІЙ САМІЙ тестовій вибірці —
    # щоб порівняння було чесним (етап 31, крок ③)
    rate = float(y_tr.mean())
    baseline_pr_auc = float(average_precision_score(y_te, [rate] * len(y_te)))

    # ── Калібрування на ОКРЕМОМУ спліті (етап 34, крок ①) ─────────────
    #
    # Ділимо TRAIN на навчання і калібрування (`calibration_split` з
    # етапа 32). ТЕСТ калібрування не бачить узагалі — інакше вибір
    # методу став би самоперевіркою.
    from src.ml.splitter import calibration_split

    cal_train_idx, cal_idx = calibration_split(len(X_tr))
    cal_report = {"applied": "none", "improves_over_none": False,
                  "ece_on_calibration": {}, "ece_on_test": {}}
    if len(cal_idx) > 0:
        cal_report = compare_calibration(
            X_tr.iloc[cal_train_idx], y_tr.iloc[cal_train_idx],
            X_tr.iloc[cal_idx], y_tr.iloc[cal_idx],
            X_te, y_te,
        )
    # ECE того, що реально застосовується. Якщо калібрування шкодить —
    # `applied = "none"`, і ми чесно показуємо ECE базової моделі, а не
    # «кращу» цифру від методу, який ми відкинули.
    applied = cal_report.get("applied", "none")
    if applied == "none":
        # Калібрування відкинуто (шкодить) -> ECE ЛИШАЄТЬСЯ тим самим.
        # Брати тут `ece_on_test["none"]` було б помилкою: воно від
        # ІНШОЇ моделі (навченої лише на fit-частині), а не від тієї, що
        # дає `ece` нижче. Два різні ECE в одному записі — це плутанина.
        cal_ece = ece
    else:
        cal_ece = cal_report["ece_on_test"][applied]

    # ── Пороги чесності (етап 34, крок ②) ─────────────────────────────
    n_pos = int(y_te.sum())
    ci_width = float(ci_high - ci_low)
    ci_width_ratio = ci_width / pr_auc if pr_auc > 0 else float("inf")
    enough_data = (
        n_pos >= MIN_TEST_POSITIVES
        and ci_width_ratio <= MAX_CI_WIDTH_RATIO
    )
    # Чому саме ці два: менше 100 позитивів або CI ширший за 50% самої
    # оцінки — і «0.0194» без контексту вводить в оману. Це НЕ про якість
    # моделі, а про те, чи вистачає даних, щоб взагалі щось стверджувати.
    data_warning = None
    if n_pos < MIN_TEST_POSITIVES:
        data_warning = (
            f"Недостатньо даних для %: {n_pos} позитивів у тесті "
            f"(мінімум {MIN_TEST_POSITIVES}) — показуємо оцінку з інтервалом"
        )
    elif ci_width_ratio > MAX_CI_WIDTH_RATIO:
        data_warning = (
            f"Недостатньо даних для %: ширина CI {ci_width:.4f} = "
            f"{ci_width_ratio * 100:.0f}% від оцінки (максимум "
            f"{MAX_CI_WIDTH_RATIO * 100:.0f}%) — показуємо оцінку "
            f"з інтервалом"
        )

    results = {
        "timestamp": datetime.now().isoformat(),
        "model": "logreg_prehoc",
        "pr_auc": round(pr_auc, 4),
        "pr_auc_ci_low": round(ci_low, 4),
        "pr_auc_ci_high": round(ci_high, 4),
        "roc_auc": round(roc_auc, 4),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
        # ④ Етап 34: ECE того, що реально застосовується, + пороги
        "calibration_expected_error": round(cal_ece, 4),
        "calibration_threshold": CALIBRATION_ECE_THRESHOLD,
        "calibration_ok": bool(cal_ece <= CALIBRATION_ECE_THRESHOLD),
        "calibration_method": applied,
        "calibration_report": cal_report,
        # ② Пороги «даних замало» для UI
        "ci_width": round(ci_width, 4),
        "ci_width_ratio": round(ci_width_ratio, 4),
        "min_test_positives": MIN_TEST_POSITIVES,
        "enough_data": bool(enough_data),
        "data_warning": data_warning,
        "recall_at_3": round(r3, 4),
        "f1_score": round(f1, 4),
        "baseline_pr_auc": round(baseline_pr_auc, 4),
        "f11_previous_model": F11_ENSEMBLE_PR_AUC,
        "data_samples": int(len(y)),
        "test_samples": int(len(y_te)),
        "test_positives": n_pos,
        "win_rate": round(float(y.mean()), 4),
        "n_prehoc_features": int(X.shape[1]),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        # Етап 35, крок ②: метадані — щоб запис був відтворюваним
        **dataset_metadata(X, y, "temporal_80_20"),
    }
    return results


def compare_models(results: dict) -> str:
    """Письмове порівняння: поточна vs baseline vs попередня модель."""
    pr = results["pr_auc"]
    base = results["baseline_pr_auc"]
    prev = results["f11_previous_model"]
    lo, hi = results["pr_auc_ci_low"], results["pr_auc_ci_high"]

    lines = [
        "=" * 72,
        "ПОРІВНЯННЯ МОДЕЛЕЙ (етап 33 PLAN_64)",
        "=" * 72,
        f"{'':28s} {'PR-AUC':>9s} {'95% CI':>21s}",
        f"{'logreg_prehoc (поточна)':28s} {pr:9.4f} "
        f"[{lo:8.4f}, {hi:8.4f}]",
        f"{'baseline_constant (частота)':28s} {base:9.4f} {'—':>21s}",
        f"{'ансамбль F11 (2026-07-04)':28s} {prev:9.4f} {'—':>21s}",
        "",
    ]

    beats_base = pr > base
    beats_prev = pr > prev
    # Чи статистично значуще? Якщо CI не покриває baseline — значуще.
    ci_excludes_base = not (lo <= base <= hi)

    lines.append(f"• б'є baseline: {'ТАК' if beats_base else 'НІ'} "
                 f"({pr:.4f} vs {base:.4f})")
    lines.append(f"• б'є попередню модель (F11): {'ТАК' if beats_prev else 'НІ'} "
                 f"({pr:.4f} vs {prev:.4f})")
    lines.append(f"• CI виключає baseline (статистично значуще): "
                 f"{'ТАК' if ci_excludes_base else 'НІ'}")
    lines.append("")
    lines.append(
        f"recall@3 = {results['recall_at_3']:.4f} на "
        f"{results['test_positives']} позитивів у тесті "
        f"(максимум {TOP_K / max(results['test_positives'], 1):.4f}) — "
        f"арифметичне обмеження, не ознака поганої моделі."
    )
    lines.append(
        f"ECE = {results['ece']:.4f} (0 = ідеальна калібрування), "
        f"Brier = {results['brier']:.4f} (менше = краще)."
    )
    lines.append("")

    # ── Калібрування (етап 34, крок ①) ────────────────────────────────
    cr = results.get("calibration_report") or {}
    ece_on_test = cr.get("ece_on_test", {})
    if ece_on_test:
        lines.append("КАЛІБРУВАННЯ НА ОКРЕМОМУ СПЛІТІ (метод обрано НЕ на тесті):")
        for name in ("none", "isotonic", "sigmoid"):
            if name not in ece_on_test:
                continue
            mark = " <- застосовано" if name == cr.get("applied") else ""
            lines.append(
                f"  {name:16s} ECE(cal)={cr['ece_on_calibration'].get(name, 0):.4f}"
                f"  ECE(test)={ece_on_test[name]:.4f}{mark}"
            )
        if cr.get("applied") == "none":
            lines.append(
                "  ВИСНОК: калібрування НЕ застосовано — воно ГІРШЕ за "
                "«нічого» на тесті. Причина: win rate у часі коливається "
                "(виміряно 13% -> 63% -> 3%), і isotonic/Platt «запам'ятовують» "
                "частоту калібрувального вікна."
            )

    # ── Пороги чесності (етап 34, крок ②) ─────────────────────────────
    ece_val = results.get("calibration_expected_error", results["ece"])
    thr = results.get("calibration_threshold", CALIBRATION_ECE_THRESHOLD)
    lines.append("")
    lines.append(f"ПОРІГ КАЛІБРУВАННЯ: ECE <= {thr}")
    lines.append(
        f"  calibration_expected_error = {ece_val:.4f} -> "
        f"{'ПРОХОДИТЬ' if ece_val <= thr else 'НЕ ПРОХОДИТЬ (обмеження)'}"
    )
    if results.get("data_warning"):
        lines.append(f"  ⚠️ {results['data_warning']}")
    else:
        lines.append(
            f"  достатньо даних: {results['test_positives']} позитивів, "
            f"CI = {results.get('ci_width_ratio', 0) * 100:.0f}% від оцінки"
        )
    lines.append("=" * 72)
    return "\n".join(lines)


def write_metrics(results: dict) -> Path:
    """Додає запис у `metrics_history.jsonl` (append, не перезапис)."""
    models_dir = Path(SETTINGS.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = models_dir / "metrics_history.jsonl"
    with open(metrics_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(results, ensure_ascii=False) + "\n")
    logger.info(f"📈 Метрики записано в {metrics_file}")
    return metrics_file


def read_latest_metrics() -> dict:
    """Читає ОСТАННІЙ запис `metrics_history.jsonl` для dashboard.

    **Навіщо читач, а не хардкод:** до етапа 33 `stats.ml_metrics` міг
    `{"pr_auc": "0.92", ...}` — число, якого не існувало (активної моделі
    не було з етапа 27). Тепер UI читає те саме, що й `docs/MODEL_CARD.md`.

    Якщо файлу немає (свіжий клон, CI — `data/` у `.gitignore`), повертає
    ПОРОЖНІЙ словник: краще показати «—», ніж вигадане число. Це і є
    антикрихкість: відсутність даних не має виглядати як результат.
    """
    models_dir = Path(SETTINGS.models_dir)
    metrics_file = models_dir / "metrics_history.jsonl"
    if not metrics_file.exists():
        return {}
    try:
        lines = metrics_file.read_text(encoding="utf-8").splitlines()
    except Exception as e:
        logger.warning(f"Не вдалося прочитати metrics_history: {e}")
        return {}
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {}


def format_metrics_for_ui() -> dict:
    """Реальні ML-метрики для dashboard/`ideas` (етапи 33-34 PLAN_64).

    **Навіщо замість хардкоду:** до етапа 33 тут стояли зафіксовані
    «ідеальні» числа PR-AUC/F1/drift — яких НЕ існувало: активної моделі
    не було з етапа 27, а UI показував вигадані відсотки.
    Неправда в UI = довіра, яку неможливо відновити.

    Значення читаються з того самого `metrics_history.jsonl`, що й
    `docs/MODEL_CARD.md` — одне джерело правди для UI і документа.

    Додає поля чесності (етап 34): `ece_ok`, `enough_data`, `data_warning`,
    `cal_warning` — щоб шаблон міг показати попередження замість
    впевненого відсотка, якого не існує.

    Якщо файлу немає (свіжий клон, CI — `data/` у `.gitignore`),
    повертає чесне «—» + пояснення: відсутність даних не має виглядати
    як результат.
    """
    from config.settings import SETTINGS as _S

    metrics_file = Path(_S.models_dir) / "metrics_history.jsonl"
    m = read_latest_metrics()

    if not m:
        return {
            "pr_auc": "—",
            "f1": "—",
            "recall_at_3": "—",
            "drift": "—",
            "version": "—",
            "model": "—",
            "updated": "—",
            "ece": "—",
            "ece_ok": False,
            "enough_data": False,
            "data_warning": "Недостатньо даних для % — метрики ще не обчислено",
            "cal_warning": None,
            "note": "метрики ще не обчислено (запустіть "
                    "`python -m src.ml.evaluate_model`)",
            "_file_exists": metrics_file.exists(),
        }

    # Drift: детектор чіпає БД, тож обгортаємо — поломка детектора не
    # має ламати весь UI (антикрихкість: деградація одного компонента
    # не поширюється на весь запит).
    try:
        from src.ml.drift_detector import detect_drift

        drift = "так" if detect_drift() else "ні"
    except Exception as e:
        logger.warning(f"Перевірка drift недоступна: {e}")
        drift = "невідомо"

    try:
        import sklearn

        version = sklearn.__version__
    except Exception:
        version = "?"

    # ②③ Пороги чесності (етап 34)
    ece = float(m.get("calibration_expected_error", m.get("ece", 1.0)))
    ece_thr = float(m.get("calibration_threshold", CALIBRATION_ECE_THRESHOLD))
    ece_ok = bool(m.get("calibration_ok", ece <= ece_thr))
    enough_data = bool(m.get("enough_data", False))
    data_warning = m.get("data_warning")

    # Якщо калібрування не пройшло поріг — попередження ЗАВЖДИ, навіть
    # коли даних достатньо: число «0.7» без калібрування не означає 70%.
    if not ece_ok:
        cal_warning = (
            f"Калібрування не відповідає реальності (ECE {ece:.3f} > "
            f"{ece_thr}) — відсоток є оцінкою для ранжування, не "
            f"ймовірністю"
        )
    else:
        cal_warning = None

    return {
        "pr_auc": f"{float(m.get('pr_auc', 0)):.3f}",
        "f1": f"{float(m.get('f1_score', 0)):.3f}",
        "recall_at_3": f"{float(m.get('recall_at_3', 0)):.3f}",
        "drift": drift,
        "version": version,
        "model": str(m.get("model", "?")),
        "updated": str(m.get("timestamp", ""))[:10],
        "ece": f"{ece:.3f}",
        "ece_ok": ece_ok,
        "enough_data": enough_data,
        "data_warning": data_warning,
        "cal_warning": cal_warning,
        "note": None,
    }


def main() -> int:
    results = evaluate_all()
    print(compare_models(results))
    write_metrics(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
