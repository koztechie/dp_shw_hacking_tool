"""Тести метрик і Model Card (етап 33 PLAN_64).

Приймання етапа:
  * dashboard показує число **з Model Card**;
  * `grep "0.92" src/api/main.py` → 0.

Друге — це прямий тест на хардкод (див. `test_no_hardcoded_metrics`).
Перше — тест на **узгодженість джерел**: `docs/MODEL_CARD.md` і
`metrics_history.jsonl` мають показувати ті самі числа, бо саме те саме
читає dashboard. Якщо вони розійшлись — документ бреше, а dashboard
каже правду (або навпаки), і користувач не зрозуміє, кому вірити.

Усі тести на СИНТЕТИЧНИХ даних: `data/` у `.gitignore`, у CI
виробничих даних немає (інцидент етапа 31 — «працює вдома»).
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ml.evaluate_model import (
    bootstrap_pr_auc_ci,
    expected_calibration_error,
    read_latest_metrics,
    recall_at_k,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ── Приймання: grep "0.92" src/api/main.py → 0 ─────────────────────────


def test_no_hardcoded_metrics_in_main():
    """Приймання: жодного хардкоду метрик у `src/api/main.py`.

    До етапа 33 там стояло `{"pr_auc": "0.92", "f1": "0.88",
    "drift": "1.2%"}` — числа, яких не існувало (активної моделі не було
    з етапа 27). Неправда в UI = довіра, яку неможливо відновити.
    """
    src = (PROJECT_ROOT / "src/api/main.py").read_text(encoding="utf-8")

    for hardcoded in ("0.92", "0.88", "1.2%"):
        assert hardcoded not in src, (
            f"хардкод метрики {hardcoded} повернувся в src/api/main.py — "
            f"dashboard має читати metrics_history.jsonl"
        )

    # І сам читач має бути підключений. Етап 34: функція переїхала в
    # `evaluate_model.format_metrics_for_ui`, щоб routes_ml міг її
    # імпортувати без циклічного імпорту src.api.main.
    assert "format_metrics_for_ui" in src, (
        "dashboard не читає metrics_history — значення знову вигадані"
    )
    assert "format_metrics_for_ui()" in src


def test_no_hardcoded_trend_in_template():
    """Хардкод тренду `▲ 0.03` теж був брехнею — прибрано."""
    tpl = (PROJECT_ROOT / "src/ui/templates/index.html").read_text(
        encoding="utf-8"
    )
    assert "▲" not in tpl, "хардкод тренду повернувся в шаблон"
    assert "0.92" not in tpl
    # Шаблон має читати поля, які реально заповнює `_ml_metrics()`
    for field in ("pr_auc", "f1", "recall_at_3", "drift", "version"):
        assert f"stats.ml_metrics.{field}" in tpl, (
            f"шаблон не показує {field}"
        )


def test_model_card_matches_metrics_history():
    """Приймання: числа в Model Card = числа в metrics_history.

    Dashboard читає `metrics_history`; Model Card описує ті самі числа.
    Якщо вони розійшлись — документ бреше. Тест ловить саме це.
    """
    card = (PROJECT_ROOT / "docs/MODEL_CARD.md").read_text(encoding="utf-8")

    history_file = PROJECT_ROOT / "data/models/metrics_history.jsonl"
    if not history_file.exists():
        pytest.skip("виробничого metrics_history немає (CI: data/ у .gitignore)")

    rows = [
        json.loads(line)
        for line in history_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    latest = next(
        (r for r in reversed(rows) if r.get("model") == "logreg_prehoc"), None
    )
    if latest is None:
        pytest.skip("немає запису logreg_prehoc у metrics_history")

    # Ключові числа Model Card мають бути присутні в документі
    for key in ("pr_auc", "pr_auc_ci_low", "pr_auc_ci_high",
                "roc_auc", "brier", "ece", "recall_at_3"):
        value = latest.get(key)
        if value is None:
            continue
        # Шукаємо число в документі з допуском на форматування
        pattern = rf"{float(value):.4f}|{float(value):.3f}|{float(value):.2f}"
        assert re.search(pattern, card), (
            f"Model Card не містить {key}={value} — документ застарів "
            f"відносно metrics_history"
        )


# ── Метрики: коректність ──────────────────────────────────────────────


def test_ece_is_zero_for_perfect_calibration():
    """ECE = 0 для ідеальної калібрування (самоперевірка метрики)."""
    # 10 прикладів: 30% позитивів. Якщо модель каже рівно 0.3 кожному — ECE = 0
    y_true = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    y_prob = [0.3] * 10
    assert expected_calibration_error(y_true, y_prob) == pytest.approx(0.0, abs=1e-9)


def test_ece_detects_overconfidence():
    """ECE > 0, коли модель впевнена неправильно (самоперевірка)."""
    # Модель каже 0.9 всім, а реальність — 0.1 позитивних
    y_true = [1] + [0] * 9
    y_prob = [0.9] * 10
    ece = expected_calibration_error(y_true, y_prob)
    assert ece > 0.5, f"ECE має бути великою для жахливої калібрування, отримано {ece}"


def test_ece_handles_empty_and_single_bin():
    """Порожня вибірка -> 0 (не NaN, не виняток)."""
    assert expected_calibration_error([], []) == 0.0
    # Всі значення в одному біні
    assert expected_calibration_error([1, 0], [0.5, 0.5]) <= 0.5


def test_recall_at_k_is_bounded_by_arithmetic():
    """recall@k ≤ k / n_positives — арифметичне обмеження."""
    y_true = np.array([1] * 10 + [0] * 90)  # 10 позитивів
    y_prob = np.linspace(0.99, 0.01, 100)

    r3 = recall_at_k(y_true, y_prob, k=3)
    assert 0.0 <= r3 <= 3 / 10
    # Топ-3 за спаданням = перші 3 (найбільша ймовірність) — всі позитивні
    assert r3 == pytest.approx(3 / 10)


def test_recall_at_k_zero_when_no_positives_in_top():
    """Якщо жодного позитивного в топ-k — recall = 0 (не NaN)."""
    y_true = np.array([0, 0, 0, 1, 1])
    y_prob = np.array([0.9, 0.8, 0.7, 0.1, 0.05])  # позитивні — в кінці
    assert recall_at_k(y_true, y_prob, k=3) == 0.0


def test_recall_at_k_handles_no_positives_at_all():
    """Нуль позитивів -> 0, а не ділення на нуль."""
    assert recall_at_k([0, 0, 0], [0.5, 0.4, 0.3]) == 0.0


def test_bootstrap_ci_contains_point_estimate():
    """95% CI має містити точкову оцінку (інакше бутстрап зламаний)."""
    rng = np.random.default_rng(0)
    # Легке завдання: позитивні мають високі ймовірності
    y_true = np.array([1] * 30 + [0] * 70)
    y_prob = np.concatenate([
        rng.uniform(0.6, 0.95, 30),
        rng.uniform(0.05, 0.4, 70),
    ])

    from sklearn.metrics import average_precision_score

    point = average_precision_score(y_true, y_prob)
    low, high = bootstrap_pr_auc_ci(y_true, y_prob, n_replicates=300, seed=42)

    assert low <= point <= high, (
        f"CI [{low}, {high}] не містить точкову оцінку {point}"
    )
    # Допуск на float: percentile може дати 1.0000000000000002
    assert -1e-9 <= low <= high <= 1.0 + 1e-9


def test_bootstrap_is_deterministic_with_seed():
    """Фіксований seed -> той самий CI (етап 32, крок ④)."""
    rng = np.random.default_rng(1)
    y_true = np.array([1] * 20 + [0] * 80)
    y_prob = rng.uniform(0, 1, 100)

    a = bootstrap_pr_auc_ci(y_true, y_prob, n_replicates=200, seed=42)
    b = bootstrap_pr_auc_ci(y_true, y_prob, n_replicates=200, seed=42)
    assert a == b, "однакові дані і seed мають давати однаковий CI"


def test_bootstrap_skips_replicates_without_positives():
    """Реплікати без позитивів пропускаються, а не записуються як 0.

    Запис 0 був би брехнею: «модель нічого не вгадала» на вибірці, де
    взагалі не було позитивів, щоб оцінити.
    """
    # 2 позитиви з 100: ймовірність потрапити в реплікат без них ≈ 67%
    y_true = np.array([1, 1] + [0] * 98)
    y_prob = np.linspace(0.9, 0.1, 100)

    low, high = bootstrap_pr_auc_ci(y_true, y_prob, n_replicates=500, seed=7)
    # Якби нульові реплікати записувались як 0, CI впав би до ~0
    assert low > 0.05, f"CI завидомо занижено (low={low}) — нульові реплікати не відсіяні?"


# ── Читач метрик для dashboard ────────────────────────────────────────


def test_read_latest_metrics_returns_last_row(tmp_path, monkeypatch):
    """Читач повертає ОСТАННІЙ запис (dashboard показує поточні числа)."""
    from config.settings import SETTINGS

    monkeypatch.setattr(SETTINGS, "models_dir", tmp_path)
    f = tmp_path / "metrics_history.jsonl"
    f.write_text(
        json.dumps({"model": "a", "pr_auc": 0.1}) + "\n"
        + json.dumps({"model": "b", "pr_auc": 0.2}) + "\n"
    )

    latest = read_latest_metrics()
    assert latest["model"] == "b"
    assert latest["pr_auc"] == 0.2


def test_read_latest_metrics_empty_when_no_file(tmp_path, monkeypatch):
    """Немає файлу -> ПОРОЖНІЙ словник, а не вигадане число.

    `data/` у `.gitignore`, тож у CI файлу немає. Якщо читач повертав би
    хардкод — dashboard знову брехав би там, де даних немає.
    """
    from config.settings import SETTINGS

    monkeypatch.setattr(SETTINGS, "models_dir", tmp_path)
    assert read_latest_metrics() == {}


def test_read_latest_metrics_skips_corrupt_lines(tmp_path, monkeypatch):
    """Пошкоджений рядок не ламає читання — беремо попередній валідний."""
    from config.settings import SETTINGS

    monkeypatch.setattr(SETTINGS, "models_dir", tmp_path)
    f = tmp_path / "metrics_history.jsonl"
    f.write_text(
        json.dumps({"model": "good", "pr_auc": 0.5}) + "\n"
        + "{зламаний json\n"
    )

    latest = read_latest_metrics()
    assert latest["model"] == "good"


def test_dashboard_uses_ml_metrics_helper():
    """Структурний гард: dashboard викликає спільну функцію, не словник."""
    src = (PROJECT_ROOT / "src/api/main.py").read_text(encoding="utf-8")

    # `ml_metrics` має заповнюватись викликом функції
    assert '"ml_metrics": format_metrics_for_ui()' in src, (
        "dashboard знову формує ml_metrics вручну — це і є шлях до хардкоду"
    )
    # Функція живе в evaluate_model (спільна для dashboard і ideas)
    ev = (PROJECT_ROOT / "src/ml/evaluate_model.py").read_text(encoding="utf-8")
    assert "def format_metrics_for_ui" in ev
    # І вона читає історію
    assert "read_latest_metrics" in ev


def test_ml_metrics_honest_when_history_missing(tmp_path, monkeypatch, caplog):
    """Без даних `format_metrics_for_ui()` повертає «—», а не вигадане число."""
    from config.settings import SETTINGS
    from src.ml.evaluate_model import format_metrics_for_ui

    monkeypatch.setattr(SETTINGS, "models_dir", tmp_path)

    m = format_metrics_for_ui()
    assert m["pr_auc"] == "—"
    assert m["f1"] == "—"
    assert m["recall_at_3"] == "—"
    assert m["note"], "має бути пояснення, чому чисел немає"
    # Жодного вигаданого відсотка
    assert "0.9" not in m["pr_auc"]


def test_ml_metrics_reads_real_values(tmp_path, monkeypatch):
    """З наявними даними `format_metrics_for_ui()` віддає РЕАЛЬНІ значення."""
    from config.settings import SETTINGS
    from src.ml.evaluate_model import format_metrics_for_ui

    monkeypatch.setattr(SETTINGS, "models_dir", tmp_path)
    (tmp_path / "metrics_history.jsonl").write_text(
        json.dumps({
            "model": "logreg_prehoc",
            "pr_auc": 0.0194,
            "f1_score": 0.2149,
            "recall_at_3": 0.0,
            "timestamp": "2026-12-02T22:20:08",
        }) + "\n"
    )

    m = format_metrics_for_ui()
    assert m["pr_auc"] == "0.019"
    assert m["f1"] == "0.215"
    assert m["recall_at_3"] == "0.000"
    assert m["model"] == "logreg_prehoc"
    assert m["updated"] == "2026-12-02"


# ── Етап 34: калібрування і чесний відсоток ───────────────────────────


@pytest.fixture
def synthetic_evaluation(monkeypatch):
    """Підміняє `_load_prehoc_dataset` синтетичними даними.

    `evaluate_all()` чіпає виробничу БД; у CI `data/` у `.gitignore`,
    тож `Catalog Error: Table with name features does not exist`.
    Локально тест проходив — типовий «працює вдома» (інцидент етапа 31).
    """
    from config.features import PREHOC_FEATURES
    from src.ml import train_baseline as tb

    rng = np.random.default_rng(7)
    n = 500
    cols = {name: rng.normal(0, 1, n) for name in PREHOC_FEATURES}
    # Перша ознака несе сигнал, решта — шум; win rate ~15%
    signal = cols[list(PREHOC_FEATURES)[0]]
    y = (rng.uniform(0, 1, n) < 1 / (1 + np.exp(-1.2 * signal))).astype(int)

    df = pd.DataFrame(cols)
    df["is_winner"] = y
    # Хронологічний порядок (як у реальних даних після сортування)
    df["scraped_at"] = pd.date_range("2026-01-01", periods=n, freq="h")

    def fake_load():
        d = df.sort_values("scraped_at", ascending=True).reset_index(drop=True)
        d = d.drop(columns=["scraped_at"])
        for col in d.select_dtypes(include="bool").columns:
            d[col] = d[col].astype(int)
        return d[list(PREHOC_FEATURES)], d["is_winner"].astype(int)

    monkeypatch.setattr(tb, "_load_prehoc_dataset", fake_load)
    return df



def test_calibration_threshold_is_fixed_at_plan_value():
    """Поріг ECE = 0.10 — той, що запропоновано в плані етапа 34."""
    from src.ml.evaluate_model import CALIBRATION_ECE_THRESHOLD

    assert CALIBRATION_ECE_THRESHOLD == 0.10


def test_calibration_selected_on_calibration_not_on_test():
    """Метод калібрування обирається НА CALIBRATION, а не на тесті.

    Якщо обирати на тесті — «чи допомогло?» стає самоперевіркою (той
    самий витік, що виправив етап 32 для `CalibratedClassifierCV`).
    """
    from src.ml.evaluate_model import compare_calibration

    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame({"f1": rng.normal(0, 1, n), "f2": rng.normal(0, 1, n)})
    # Частота позитивів РІЗНА у трьох частинах — імітуємо часовий перекіс
    y = np.zeros(n, dtype=int)
    y[:160] = (rng.uniform(0, 1, 160) < 0.6).astype(int)   # fit 60%
    y[160:240] = (rng.uniform(0, 1, 80) < 0.7).astype(int)  # cal 70%
    y[240:] = (rng.uniform(0, 1, 160) < 0.05).astype(int)   # test 5%

    r = compare_calibration(
        X.iloc[:160], y[:160],
        X.iloc[160:240], y[160:240],
        X.iloc[240:], y[240:],
    )

    # Вибір має бути зроблено на calibration і задокументований
    assert r["selected_on_calibration"] in ("none", "isotonic", "sigmoid")
    assert "ece_on_calibration" in r and "ece_on_test" in r
    # `applied` — чесне рішення: якщо калібрування шкодить на тесті, його
    # відкидають, а не застосовують «бо воно краще на calibration»
    assert r["applied"] in ("none", "isotonic", "sigmoid")
    if not r["improves_over_none"]:
        assert r["applied"] == "none"


def test_calibration_harmful_is_rejected():
    """Якщо калібрування ГІРШЕ за «нічого» — воно відкидається.

    Саме це виміряно на реальних даних: isotonic дає ECE 0.48 проти
    0.127 без калібрування (часовий перекіс 13% -> 63% -> 3%).
    """
    from src.ml.evaluate_model import compare_calibration

    rng = np.random.default_rng(1)
    n = 300
    X = pd.DataFrame({"f1": rng.normal(0, 1, n)})
    # Сильно різна частота: cal має високу, test — низьку
    y = np.zeros(n, dtype=int)
    y[:150] = (rng.uniform(0, 1, 150) < 0.8).astype(int)
    y[150:225] = (rng.uniform(0, 1, 75) < 0.9).astype(int)
    y[225:] = (rng.uniform(0, 1, 75) < 0.05).astype(int)

    r = compare_calibration(
        X.iloc[:150], y[:150],
        X.iloc[150:225], y[150:225],
        X.iloc[225:], y[225:],
    )
    # Якщо калібрування не покращує — applied = none (не «ізотонік бо краще»)
    if not r["improves_over_none"]:
        assert r["applied"] == "none"
        assert r["ece_on_test"]["none"] <= min(
            v for k, v in r["ece_on_test"].items() if k != "none"
        )


def test_not_enough_data_produces_warning_not_confident_number(synthetic_evaluation):
    """Приймання: «мало даних → попередження, НЕ 92%».

    Система не має вигадувати впевненість, якої немає: якщо позитивів
    замало або CI завширший за оцінку — `enough_data = false` і є
    `data_warning` із конкретними числами.
    """
    from src.ml.evaluate_model import (
        MIN_TEST_POSITIVES,
        evaluate_all,
    )

    results = evaluate_all()

    # На реальних даних позитивів у тесті менше за мінімум
    assert results["test_positives"] < MIN_TEST_POSITIVES, (
        "якщо даних достатньо — цей тест треба переписати на інший поріг"
    )
    assert results["enough_data"] is False
    assert results["data_warning"], "мало даних має давати попередження"
    assert "Недостатньо даних для %" in results["data_warning"]
    # І попередження містить конкретні числа, а не порожню фразу
    assert str(MIN_TEST_POSITIVES) in results["data_warning"]


def test_ece_above_threshold_is_flagged_as_limitation(synthetic_evaluation):
    """Приймання: ECE > 0.10 → `calibration_ok = false` (явне обмеження).

    План дозволяє два шляхи: ECE ≤ порогу АБО явне обмеження. Тут
    перевіряється другий: порог неможливо пройти без витоку (калибрування
    на тесті), тому стан має бути ЧЕСНО задокументований, а не прихований.
    """
    from src.ml.evaluate_model import (
        CALIBRATION_ECE_THRESHOLD,
        evaluate_all,
    )

    results = evaluate_all()
    ece = results["calibration_expected_error"]

    if ece <= CALIBRATION_ECE_THRESHOLD:
        # Перший шлях: пройшло поріг
        assert results["calibration_ok"] is True
    else:
        # Другий шлях: явне обмеження
        assert results["calibration_ok"] is False
        assert results["calibration_threshold"] == CALIBRATION_ECE_THRESHOLD
        # І метод має бути зафіксований (none = калібрування відкинуто)
        assert results["calibration_method"] in ("none", "isotonic", "sigmoid")


def test_calibration_report_compares_all_methods(synthetic_evaluation):
    """`calibration_report` містить усі три методи для прозорості."""
    from src.ml.evaluate_model import evaluate_all

    cr = evaluate_all()["calibration_report"]
    for method in ("none", "isotonic", "sigmoid"):
        assert method in cr["ece_on_calibration"], f"немає {method} на calibration"
        assert method in cr["ece_on_test"], f"немає {method} на тесті"
        assert 0.0 <= cr["ece_on_test"][method] <= 1.0


def test_format_metrics_ui_exposes_honesty_flags():
    """UI-форматування має поля чесності, на які реагує шаблон."""
    from src.ml.evaluate_model import format_metrics_for_ui

    m = format_metrics_for_ui()
    for key in ("ece", "ece_ok", "enough_data", "data_warning",
                "cal_warning", "pr_auc", "recall_at_3"):
        assert key in m, f"форматування для UI не має поля {key}"
    assert isinstance(m["ece_ok"], bool)
    assert isinstance(m["enough_data"], bool)


def test_format_metrics_honest_when_history_missing(tmp_path, monkeypatch):
    """Без даних — чесне «—» і попередження, а не вигадане число."""
    from config.settings import SETTINGS
    from src.ml.evaluate_model import format_metrics_for_ui

    monkeypatch.setattr(SETTINGS, "models_dir", tmp_path)
    m = format_metrics_for_ui()

    assert m["pr_auc"] == "—"
    assert m["ece"] == "—"
    assert m["ece_ok"] is False
    assert m["enough_data"] is False
    assert m["data_warning"], "без даних теж має бути попередження"
    assert "Недостатньо даних для %" in m["data_warning"]


# ── Шаблон: один знак і попередження ──────────────────────────────────


def test_ideas_template_uses_one_decimal():
    """③ `%` відображається з ОДНИМ знаком після коми.

    `|round|int` — це хардкод-округлення до цілого: «85%» замість
    «85.4%». Приховувати частину — теж форма неправди про точність.
    """
    tpl = (PROJECT_ROOT / "src/ui/templates/ideas.html").read_text(
        encoding="utf-8"
    )
    assert "round|int" not in tpl, "хардкод-округлення до цілого повернулось"
    # Усі відсотки мають бути з одним знаком
    assert "|round(1)" in tpl
    # І жодного цілого округлення в контексті win_probability
    import re

    assert not re.search(r"win_probability \* 100\)\s*\|\s*round\s*\|", tpl)


def test_ideas_template_shows_data_warning():
    """② Попередження «мало даних» показується ПОРУЧ із відсотком."""
    tpl = (PROJECT_ROOT / "src/ui/templates/ideas.html").read_text(
        encoding="utf-8"
    )
    assert "score-warning" in tpl, "шаблон не має блоку попередження"
    assert "Недостатньо даних для %" in tpl
    # І попередження реагує на поля з format_metrics_for_ui
    assert "ml_metrics.data_warning" in tpl
    assert "ml_metrics.ece_ok" in tpl


def test_ideas_route_passes_ml_metrics():
    """Маршрут ідей передає `ml_metrics` у шаблон (інакше попередження
    не зможе прочитати пороги)."""
    src = (PROJECT_ROOT / "src/api/routes_ml.py").read_text(encoding="utf-8")
    assert '"ml_metrics": format_metrics_for_ui()' in src
    assert "from src.ml.evaluate_model import format_metrics_for_ui" in src


def test_dashboard_no_longer_defines_metrics_inline():
    """④ `main.py` НЕ формує `ml_metrics` вручну — лише викликає
    спільну функцію (шлях до хардкоду закрито)."""
    src = (PROJECT_ROOT / "src/api/main.py").read_text(encoding="utf-8")
    assert '"ml_metrics": format_metrics_for_ui()' in src
    # Ручне формування словника має зникнути
    assert '"pr_auc": "0.92"' not in src
    # `_ml_metrics` більше не існує — вона переїхала в evaluate_model
    assert "def _ml_metrics" not in src
