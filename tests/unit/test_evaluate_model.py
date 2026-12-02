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

    # І сам читач має бути підключений
    assert "read_latest_metrics" in src, (
        "dashboard не читає metrics_history — значення знову вигадані"
    )
    assert "_ml_metrics()" in src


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
    """Структурний гард: dashboard викликає `_ml_metrics()`, а не словник."""
    src = (PROJECT_ROOT / "src/api/main.py").read_text(encoding="utf-8")

    # `ml_metrics` має заповнюватись викликом функції
    assert '"ml_metrics": _ml_metrics()' in src, (
        "dashboard знову формує ml_metrics вручну — це і є шлях до хардкоду"
    )
    # І сама функція має читати історію
    assert "def _ml_metrics()" in src


def test_ml_metrics_honest_when_history_missing(tmp_path, monkeypatch, caplog):
    """Без даних `_ml_metrics()` повертає «—», а не вигадане число."""
    from config.settings import SETTINGS
    from src.api.main import _ml_metrics

    monkeypatch.setattr(SETTINGS, "models_dir", tmp_path)

    m = _ml_metrics()
    assert m["pr_auc"] == "—"
    assert m["f1"] == "—"
    assert m["recall_at_3"] == "—"
    assert m["note"], "має бути пояснення, чому чисел немає"
    # Жодного вигаданого відсотка
    assert "0.9" not in m["pr_auc"]


def test_ml_metrics_reads_real_values(tmp_path, monkeypatch):
    """З наявними даними `_ml_metrics()` віддає РЕАЛЬНІ значення."""
    from config.settings import SETTINGS
    from src.api.main import _ml_metrics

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

    m = _ml_metrics()
    assert m["pr_auc"] == "0.019"
    assert m["f1"] == "0.215"
    assert m["recall_at_3"] == "0.000"
    assert m["model"] == "logreg_prehoc"
    assert m["updated"] == "2026-12-02"
