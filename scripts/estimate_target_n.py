#!/usr/bin/env python3
"""Оцінка цільового обсягу даних через бутстрап PR-AUC (етап 25 PLAN_64).

Питання етапа: **при якому N набір стає достатнім?** Не «збираємо все», а
«збираємо до міри» — обмежений, вимірюваний експеримент із ціною в часі.

Метод (прозорий і відтворюваний):

  1. Беремо поточні навчальні дані (`feature_store.get_training_data`).
  2. Для кожного кандидата N: `B` разів — стратифікована вибірка N рядків,
     розбиття 75/25, навчання логістичної регресії (однакова модель для всіх
     N — бо нас цікавить вплив ОБСЯГУ, а не вибору моделі), оцінка PR-AUC
     (`average_precision_score`) на тестовій частині.
  3. 95% довірчий інтервал = 2.5/97.5 перцентилі отриманих PR-AUC.
  4. Ширина CI падає приблизно як `1/sqrt(N)` (тестова вибірка росте
     пропорційно N). Підбираємо `a` з виміряних точок і **екстраполюємо**
     на N, що перевищує наявні дані — це і є відповіддю «скільки збирати».
  5. Ціль = найменше N, при якому ширина CI ≤ порога.

Чому логістична регресія, а не майбутня модель: відносна ширина CI визначається
переважно КІЛЬКІСТЮ тестових позитивів, а не складністю моделі. Ми свідомо
тримаємо модель постійною, щоб ізоляція була саме про обсяг.

    venv/bin/python scripts/estimate_target_n.py [--bootstrap 200] [--write]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

# Поріг «корисності»: повна ширина 95% CI ≤ 0.10, тобто ±0.05 навколо
# оцінки. Для PR-AUC з базлайном ~0.14 (частка позитивів) це означає, що
# інтервал уже розрізняє «модель краща за базлайн» від «не відрізняється».
USEFUL_CI_WIDTH = 0.10

# Кандидати N для ВИМІРЮВАННЯ (не можуть перевищити наявні дані)
CANDIDATE_N = (500, 1000, 1500, 2000, 2500, 3000)
TEST_FRACTION = 0.25


def load_dataset():
    """`X` (ознаки) і `y` (ціль) з NaN, які заповнюємо медіаною."""
    from src.ml.feature_store import LightweightFeatureStore

    df = LightweightFeatureStore().get_training_data()
    from config.features import FEATURE_TARGET

    y = df[FEATURE_TARGET].astype(int).to_numpy()
    X = df.drop(columns=[FEATURE_TARGET, "scraped_at"], errors="ignore")
    # Медіана по колонці: NULL етапа 24 (GitHub не знято) не має ставати 0 —
    # медіана ігнорує NaN, тож «невідомо» лишається «невідомо» для скейлера.
    X = X.fillna(X.median(numeric_only=True))
    return X.to_numpy(dtype=float), y, list(X.columns)


def _fit_predict(X, y, train_idx, test_idx):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X[train_idx])
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(scaler.transform(X[train_idx]), y[train_idx])
    proba = model.predict_proba(scaler.transform(X[test_idx]))[:, 1]
    return average_precision_score(y[test_idx], proba)


def bootstrap_ci(X, y, n: int, bootstrap: int, rng) -> tuple[float, float, float]:
    """(середнє PR-AUC, низ, верх) для набору розміром `n`."""
    from sklearn.model_selection import train_test_split

    scores = []
    all_idx = np.arange(len(y))
    for _ in range(bootstrap):
        picked = rng.choice(all_idx, size=n, replace=False)
        # Стратифікація по цілі — інакше можна випадково не набрати позитивів
        try:
            tr, te = train_test_split(
                picked, test_size=TEST_FRACTION, stratify=y[picked],
                random_state=int(rng.integers(1 << 30)),
            )
        except ValueError:
            tr, te = train_test_split(picked, test_size=TEST_FRACTION,
                                      random_state=int(rng.integers(1 << 30)))
        if len(np.unique(y[te])) < 2:
            continue
        scores.append(_fit_predict(X, y, tr, te))

    if not scores:
        return float("nan"), float("nan"), float("nan")
    arr = np.asarray(scores)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def extrapolate_target_n(measured: list[tuple[int, float]], threshold: float) -> tuple:
    """Підбирає `a` у `width ≈ a / sqrt(N)` і розв'язує для порога.

    `measured` — [(N, ширина CI)]. Повертає (a, N_ціль, пояснення).
    """
    xs = np.array([n for n, _ in measured], dtype=float)
    ys = np.array([w for _, w in measured], dtype=float)
    # a = width * sqrt(N) — беремо середнє по точках (вага рівний)
    a_values = ys * np.sqrt(xs)
    a = float(np.mean(a_values))
    spread = float(np.std(a_values) / a) if a else float("inf")
    target_n = int(np.ceil((a / threshold) ** 2))
    return a, target_n, spread


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bootstrap", type=int, default=200,
                        help="кількість повторень на кожне N (типово 200)")
    parser.add_argument("--threshold", type=float, default=USEFUL_CI_WIDTH,
                        help=f"поріг ширини CI, вважається «корисним» (типово {USEFUL_CI_WIDTH})")
    parser.add_argument("--write", action="store_true",
                        help="записати звіт у docs/DATA_TARGET.md")
    args = parser.parse_args()

    X, y, feature_names = load_dataset()
    n_total = len(y)
    positives = int(y.sum())
    rate = positives / n_total
    print(f"Дані: {n_total} рядків, {positives} позитивів ({rate:.1%}), "
          f"{X.shape[1]} ознак")
    print(f"Базлайн PR-AUC (випадковий) = {rate:.4f}\n")

    rng = np.random.default_rng(20261202)   # фіксований seed -> відтворювано
    measured = []
    print(f"{'N':>6} | {'сер. PR-AUC':>10} | {'95% CI':>22} | {'ширина':>8} | позитивів у тесті")
    print("-" * 78)
    for n in CANDIDATE_N:
        if n > n_total:
            continue
        mean, lo, hi = bootstrap_ci(X, y, n, args.bootstrap, rng)
        width = hi - lo
        measured.append((n, width))
        print(f"{n:>6} | {mean:>10.4f} | [{lo:>8.4f}, {hi:>8.4f}] | {width:>8.4f} | "
              f"~{int(n * TEST_FRACTION * rate)}")

    if not measured:
        print("Немає виміряних точок.")
        return 1

    a, target_n, spread = extrapolate_target_n(measured, args.threshold)
    current_width = measured[-1][1]
    print(f"\nПідгонка width ≈ a/sqrt(N): a = {a:.1f} "
          f"(розвіювання a по точках {spread:.1%} — чим менше, тим краще модель екстраполяції)")
    print(f"Поточне N = {n_total} -> ширина CI ≈ {current_width:.4f}")
    print(f"Поріог корисності: {args.threshold}")
    print(f"ЦІЛЬ: N ≈ {target_n} (щоб ширина CI ≤ {args.threshold})")
    need = target_n - n_total
    print(f"Потрібно зібрати ще ≈ {max(0, need)} проєктів "
          f"(≈ {max(0, need) // 30}-{max(0, need) // 15} хакатонів по ~15-30 проєктів)")

    if args.write:
        out = ROOT / "docs" / "DATA_TARGET.md"
        lines = [
            "# Ціль обсягу даних (етап 25 PLAN_64)",
            "",
            "Згенеровано: `scripts/estimate_target_n.py --write` "
            f"(seed=20261202, bootstrap={args.bootstrap}).",
            "",
            "## Метод",
            "",
            "Для кожного кандидата **N** — `B` повторень: стратифікована вибірка",
            "N рядків → розбиття "
            f"{int((1 - TEST_FRACTION) * 100)}/{int(TEST_FRACTION * 100)} → "
            "логістична регресія (однакова для всіх N) → PR-AUC на тесті.",
            "95% CI = перцентилі 2.5/97.5.",
            "",
            "**Чому модель постійна:** нас цікавить вплив ОБСЯГУ, а не вибору",
            "моделі; відносна ширина CI визначається переважно кількістю",
            "тестових позитивів.",
            "",
            "## Дані",
            "",
            f"- рядків: **{n_total}**, позитивів: **{positives}** ({rate:.1%})",
            f"- ознак: {X.shape[1]}, ціль: `is_winner`",
            f"- базлайн PR-AUC (випадковий) = {rate:.4f}",
            "",
            "## Виміряні точки",
            "",
            "| N | сер. PR-AUC | 95% CI | ширина |",
            "|---:|---:|---:|---:|",
        ]
        # повторюємо вимір, щоб звіт містив ті самі числа (seed той самий)
        rng2 = np.random.default_rng(20261202)
        for n in CANDIDATE_N:
            if n > n_total:
                continue
            mean, lo, hi = bootstrap_ci(X, y, n, args.bootstrap, rng2)
            lines.append(f"| {n} | {mean:.4f} | [{lo:.4f}, {hi:.4f}] | {hi - lo:.4f} |")
        lines += [
            "",
            "## Екстраполяція",
            "",
            f"Ширина CI ≈ `a / sqrt(N)` з **a = {a:.1f}** "
            f"(розвіювання по точках {spread:.1%}).",
            "",
            f"**Поріг корисності: ширина ≤ {args.threshold}** (тобто ±"
            f"{args.threshold / 2:.2f} навколо оцінки) — при базлайні "
            f"{rate:.3f} це дозволяє розрізнити «модель краща за випадкову» "
            "від «не відрізняється».",
            "",
            f"## Ціль: **N ≈ {target_n}** проєктів",
            "",
            f"- поточне: **{n_total}**",
            f"- потрібно ще: **≈ {max(0, need)}**",
            "",
            "Це ОБҐРУНТОВАНА ЦІЛЬ, а не «зібрати все»: вище цього значення",
            "інтервал уже менш корисний, ніж ціна додаткового скрейпу "
            "(час, ліміти, robots/ToS).",
            "",
        ]
        out.write_text("\n".join(lines), encoding="utf-8")
        print(f"\n✅ Звіт записано: {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
