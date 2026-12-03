"""Тести політики перенавчання і дрейфу (етап 36 PLAN_64).

Приймання етапа:
  * штучний запис у `feedback` запускає «є готовність до перенавчання»
    у `/ml/retrain-check`;
  * PSI-поріг тригерить стан у UI/логу.

Перше перевіряється тут (політика — чиста функція, без HTTP і без БД) і
інтеграційно в `test_routes_ml_pages.py`. Друге — тут (`assess_drift`)
і в UI-шаблоні.

**Чому політика живе окремо від маршрута:** якщо правило «N фактів АБО
D днів» житиме в `if` у маршруті, його неможливо перевірити без HTTP і
БД — і воно неминуче розійдеться з тим, що показує UI.
"""
import json

import pytest

from src.ml.retrain_policy import (
    FEEDBACK_THRESHOLD,
    RETRAIN_DAYS,
    assess_readiness,
    format_readiness,
)


# ── Політика: чотири незалежні тригери ────────────────────────────────


def test_no_model_triggers_readiness():
    """Відсутність моделі — перший і найочевидніший тригер."""
    r = assess_readiness(has_model=False, new_feedback=0,
                         days_since_train=1.0, drift=False)
    assert r["ready"] is True
    assert any("моделі немає" in x for x in r["reasons"])


def test_feedback_threshold_triggers():
    """Приймання: нові факти feedback -> готовність (крок ①).

    Саме цей тригер НЕ існував до етапа 36: система не вчилась з
    реальних результатів прогнозів, а лише з нових хакатонів.
    """
    r = assess_readiness(has_model=True, new_feedback=FEEDBACK_THRESHOLD,
                         days_since_train=1.0, drift=False)
    assert r["ready"] is True
    assert any("фактів feedback" in x for x in r["reasons"]), r["reasons"]
    # І число порогу — у самому повідомленні (UI показує «10»)
    assert str(FEEDBACK_THRESHOLD) in " ".join(r["reasons"])


def test_feedback_below_threshold_does_not_trigger():
    """Один-два факти — не привід перенавчатись (інакше кожен клік
    запускав би тренування)."""
    r = assess_readiness(has_model=True, new_feedback=FEEDBACK_THRESHOLD - 1,
                         days_since_train=1.0, drift=False)
    assert r["ready"] is False
    assert r["reasons"] == []


def test_days_threshold_triggers():
    """Часовий гард: фактів мало, але модель старіє."""
    r = assess_readiness(has_model=True, new_feedback=0,
                         days_since_train=float(RETRAIN_DAYS), drift=False)
    assert r["ready"] is True
    assert any("днів" in x for x in r["reasons"])


def test_days_below_threshold_does_not_trigger():
    r = assess_readiness(has_model=True, new_feedback=0,
                         days_since_train=RETRAIN_DAYS - 1, drift=False)
    assert r["ready"] is False


def test_drift_triggers_readiness():
    """② Дрейф — третій незалежний тригер готовності."""
    r = assess_readiness(has_model=True, new_feedback=0,
                         days_since_train=1.0, drift=True)
    assert r["ready"] is True
    assert any("дрейф" in x for x in r["reasons"])


def test_new_hackathons_trigger():
    """Первісний тригер (до етапа) лишився — нові хакатони = нові ознаки."""
    from src.ml.retrain_policy import NEW_HACKATHONS_THRESHOLD

    r = assess_readiness(has_model=True, new_feedback=0,
                         days_since_train=1.0, drift=False,
                         new_hackathons=NEW_HACKATHONS_THRESHOLD)
    assert r["ready"] is True
    assert any("хакатонів" in x for x in r["reasons"])

    r2 = assess_readiness(has_model=True, new_feedback=0,
                          days_since_train=1.0, drift=False,
                          new_hackathons=NEW_HACKATHONS_THRESHOLD - 1)
    assert r2["ready"] is False


def test_unmeasurable_feedback_does_not_fake_zero():
    """`new_feedback = -1` (не вдалося виміряти) -> тригер НЕ спрацьовує.

    **Чесність:** підмінювати невідомість на «0 фактів» означало б
    приховати те, що ми не знаємо. Краще не приймати рішення, ніж
    прийняти хибне.
    """
    r = assess_readiness(has_model=True, new_feedback=-1,
                         days_since_train=1.0, drift=False)
    assert r["ready"] is False
    assert r["facts"]["feedback_measurable"] is False
    # і в тексті не має бути «0 нових фактів» як ствердження
    assert "0 нових фактів" not in format_readiness(r)


def test_readiness_text_is_human_readable():
    """UI отримує готове речення, а не JSON."""
    ready = assess_readiness(has_model=False, new_feedback=0,
                             days_since_train=1.0)
    assert format_readiness(ready).startswith("✅")

    not_ready = assess_readiness(has_model=True, new_feedback=0,
                                 days_since_train=1.0)
    assert format_readiness(not_ready).startswith("Немає потреби")


# ── Дрейф: конкретна дія, а не просто лог (крок ②) ────────────────────


def test_psi_threshold_is_named_constant():
    """Поріг PSI — ім'я, яке можна цитувати в сповіщенні й тестувати."""
    from src.ml.drift_detector import PSI_THRESHOLD

    assert PSI_THRESHOLD == 0.2


def test_assess_drift_returns_actionable_payload():
    """`assess_drift()` повертає ЧИСЛО + СПОВІЩЕННЯ + ПРОПОЗИЦІЮ.

    До етапа 36 був `logger.info(...)` і `return True` — це не дія:
    ніхто не бачив сповіщення, і пропозиції не існувало.
    """
    from src.ml.drift_detector import assess_drift

    r = assess_drift()
    for key in ("drifted", "checked", "psi", "psi_threshold",
                "drift_count", "drift_threshold", "drifted_features",
                "notification", "proposal", "note"):
        assert key in r, f"результат не містить {key}"

    if r["checked"] and r["drifted"]:
        # Дія: сповіщення з ЧИСЛОМ і пропозиція з КОНКРЕТНИМ кроком
        assert r["psi"] > r["psi_threshold"]
        assert "PSI" in r["notification"]
        assert str(r["psi_threshold"]) in r["notification"]
        assert "перенавчити" in r["proposal"]
    elif not r["checked"]:
        # Чесна невизначеність: «не перевірив» != «дрейфу немає»
        assert r["notification"] is None
        assert r["note"]


def test_drift_false_when_stable():
    """Стабільні дані -> drifted=False і БЕЗ сповіщення (не шумимо)."""
    import numpy as np
    import pandas as pd

    from src.ml.drift_detector import PSI_THRESHOLD

    # Дві однакові за розподілом частини -> PSI ~0
    rng = np.random.default_rng(0)
    n = 1000
    df = pd.DataFrame({
        "description_length": rng.normal(100, 10, n),
        "tech_count": rng.normal(5, 1, n),
        "novelty_score": rng.uniform(0, 1, n),
        "prize_numeric": rng.uniform(0, 1000, n),
        "likes": rng.normal(10, 2, n),
        "uses_sponsor_tech": rng.integers(0, 2, n),
        "has_video_demo": rng.integers(0, 2, n),
        "has_github": rng.integers(0, 2, n),
    })
    from src.ml.drift_detector import calculate_psi

    split = int(n * 0.8)
    psi = calculate_psi(df.iloc[:split], df.iloc[split:])
    assert psi < PSI_THRESHOLD, f"синтетичні однакові дані мають мати малий PSI, отримано {psi}"


def test_detect_drift_bool_wrapper_still_works():
    """Наявні споживачі (`evaluate_model`, маршрут) чекають bool."""
    from src.ml.drift_detector import assess_drift, detect_drift

    assert isinstance(detect_drift(), bool)
    assert detect_drift() == assess_drift()["drifted"]


# ── experiments: гіпотеза -> результат (крок ③) ────────────────────────


def test_experiments_table_has_hypothesis_column():
    """Міграція v8: `experiments` має колонку `hypothesis`.

    Без неї історія експериментів — просто набір чисел, і неможливо
    відповісти «чи справдилась гіпотеза» — тобто цикл навчання не
    замикається (саме цей етап його закриває).
    """
    import duckdb

    from config.settings import SETTINGS
    from src.db import MIGRATIONS

    # Перевіряємо ДЖЕРЕЛО (DDL), а не виробничу БД: `data/` у .gitignore,
    # тож у CI її немає.
    ddl = "\n".join(MIGRATIONS)
    assert "ALTER TABLE experiments ADD COLUMN IF NOT EXISTS hypothesis" in ddl


def test_log_experiment_writes_hypothesis(tmp_path, monkeypatch):
    """Коже тренування пише рядок «гіпотеза -> результат» (крок ③)."""
    from unittest.mock import MagicMock, patch

    from src.ml import experiment_tracker as et

    monkeypatch.setattr(et, "SETTINGS",
                        type("S", (), {"models_dir": tmp_path})())
    monkeypatch.setattr(et, "DB_PATH", str(tmp_path / "nope.duckdb"))

    mock_con = MagicMock()
    with patch.object(et, "duckdb") as mock_duckdb, \
         patch("src.ml.champion.archive_model",
               return_value=tmp_path / "archived.pkl") as mock_arch:
        mock_duckdb.connect.return_value = mock_con

        run_id = et.log_experiment(
            "TestModel", {"lr": 0.01}, {"pr_auc": 0.5},
            model_obj=MagicMock(),
            hypothesis="логрегресія б'є частоту",
        )

    assert isinstance(run_id, str)
    # Запис у БД з гіпотезою
    sql = mock_con.execute.call_args[0][0]
    assert "INSERT INTO experiments" in sql
    assert "hypothesis" in sql
    params = mock_con.execute.call_args[0][1]
    assert params[-1] == "логрегресія б'є частоту"
    # Архів викликано (підписана модель), а не голий joblib.dump
    mock_arch.assert_called_once()
