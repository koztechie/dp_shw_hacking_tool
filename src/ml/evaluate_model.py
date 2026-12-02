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

    n_pos = int(y_te.sum())
    results = {
        "timestamp": datetime.now().isoformat(),
        "model": "logreg_prehoc",
        "pr_auc": round(pr_auc, 4),
        "pr_auc_ci_low": round(ci_low, 4),
        "pr_auc_ci_high": round(ci_high, 4),
        "roc_auc": round(roc_auc, 4),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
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


def main() -> int:
    results = evaluate_all()
    print(compare_models(results))
    write_metrics(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
