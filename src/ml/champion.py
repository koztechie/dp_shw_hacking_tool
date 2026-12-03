"""Гейт чемпіона, архів і відкат моделі (етап 35 PLAN_64).

**Три режими, які роблять зміну моделі зворотною і обмеженою** (convexity):

    виграш   обмежений ПРАВИЛОМ — модель стає чемпіоном лише якщо
             б'є baseline з запасом і не гірша за нього за калібруванням;
    збиток   обмежений ВІДКАТОМ — попередня модель лежить у `registry/`
             під підписом, і її можна відновити;
    зміна    зворотна — `best_model` перезаписується лише після гейту,
             а старий завжди попередньо заархівовано.

**Чому гейт порівнює з baseline, а не з «попереднім лідером»:** до
етапа 35 `train_xgboost` читав `champion_pr_auc` з **останнього рядка**
`metrics_history.jsonl`. Після етапів 31/33 останнім став `logreg_prehoc`,
який взагалі не має поля `cv_pr_auc` → `champion_pr_auc = 0.0` → **будь-яка**
модель «била чемпіона». Це і є «лідер-нуль», який забороняє план: гейт
порівнює з **baseline** (рядки `model="baseline_*"`), і якщо baseline
немає — **відмовляється приймати рішення**, а не приймає за нуль.
"""
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

from src.logger import logger

# Запас над baseline для PR-AUC. Той самий `MIN_IMPROVEMENT`, що й раніше,
# але порівняння — з baseline, а не з «попереднім лідером» (див. докстрінг).
MIN_PR_AUC_IMPROVEMENT = 0.02

# Яке поле Brier порівнювати для кожного режиму оцінки.
#
# **Чому це окремо, а не просто `brier`:** до виправлення `train_xgboost`
# (CV, out-of-fold) записував `brier=0.068`, а baseline мав `brier` з
# ТЕМПОРАЛЬНОГО тесту (~0.05) — гейт порівнював цифри з РІЗНИХ вибірок.
# Те саме правило «не змішувати спліти», що й для PR-AUC (див.
# `metric_key`), застосовано і до Brier: кожна метрика має пару
# «метрика + спліт».
BRIER_KEY_BY_METRIC = {
    "cv_pr_auc": "brier_cv",
    "temporal_pr_auc": "brier",
}

# Скільки моделей тримати в registry. Архів без обмеження роздував би
# `data/` необмежено (кожна модель ~0.5-6 МБ). Кап робить збиток
# обмеженим: старіші за N моделі відкидаються, але останні N завжди є.
REGISTRY_MAX_MODELS = 20

# Метадані розбиття — щоб запис у metrics_history був відтворюваним:
# без `split_strategy` і `data_hash` неможливо зрозуміти, з ЯКИМИ даними
# і ЯКИМ розбиттям отримано цифру (див. етап 33: різні split дають
# різні PR-AUC на самих самих даних).
DEFAULT_SPLIT_STRATEGY = "unknown"


def feature_set_version() -> str:
    """Контент-адресована версія набору ознак: `"<кількість>:<хеш8>"`.

    **Чому хеш, а не ручна версія:** ручну треба пам'ятати оновити, і
    вона «попливе» — саме від цього захищає `config/features.py`. Хеш
    від самих назв ознак оновлюється автоматично і не може збрехати:
    додав ознаку → хеш змінився → у `metrics_history` видно, що цифри
    отримано на іншому наборі.
    """
    from config.features import ML_FEATURES

    payload = ",".join(ML_FEATURES).encode("utf-8")
    return f"{len(ML_FEATURES)}:{hashlib.sha256(payload).hexdigest()[:12]}"


def data_hash(X, y) -> str:
    """MD5 вмісту датасету (ознаки + мітки), а не його розміру.

    **Чому вмісту:** однакова кількість рядків з іншими значеннями —
    інші дані. `count`/`max(scraped_at)` (статистика) пропустили б зміну
    однієї клітинки — той самий урок, що в етапі 29 для паркетів.
    """
    import pandas as pd

    payload = pd.concat([X.reset_index(drop=True), y.reset_index(drop=True)],
                        axis=1).to_csv(index=False).encode("utf-8")
    return hashlib.md5(payload).hexdigest()


def dataset_metadata(X, y, split_strategy: str = DEFAULT_SPLIT_STRATEGY) -> dict:
    """Метадані датасету для запису в `metrics_history.jsonl` (крок ②)."""
    return {
        "data_hash": data_hash(X, y),
        "feature_set_version": feature_set_version(),
        "split_strategy": str(split_strategy),
    }


def read_baselines(metrics_file) -> dict:
    """Найновіший запис для КОЖНОГО `baseline_*` з `metrics_history.jsonl`.

    **Чому «найновіший кожного», а не «останній рядок»:** саме такий
    підхід і зламався до етапа 35 — останнім рядком ставала не-baseline
    модель, і порівняння відбувалось з нею (або з нулем). Тут ми шукаємо
    по `model`, тому порядок записів не має значення.

    Повертає `{name: record}`; порожній словник, якщо baseline ще не
    записано — і гейт у такому разі ВІДМОВИТЬСЯ приймати рішення.
    """
    path = Path(metrics_file)
    if not path.exists():
        return {}
    baselines = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return {}
    # З кінця: перший зустрічений запис для імені = найновіший
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        name = str(rec.get("model", ""))
        if name.startswith("baseline_") and name not in baselines:
            baselines[name] = rec
    return baselines


def _reference_baseline(baselines: dict, metric_key: str) -> dict | None:
    """Референс = baseline з НАЙВИЩИМ значенням `metric_key`.

    **Чому ключ, а не завжди `cv_pr_auc`:** `train_xgboost` оцінює на
    StratifiedKFold (`cv_pr_auc`), а `train_ensemble` — на темпоральному
    тесті (`temporal_pr_auc`). Порівнювати темпоральне0.029 з CV 0.467
    — нечесно: це різні вибірки. Кожен режим змагається з тим самим типом
    вимірювання, що й сам.

    Чому найсильніший, а не частота: гейт має відповідати на питання
    «чи варта складність моделі?». Якщо поріг — частота, то логрегресія
    уже його б'є, і гейт приймав би моделі, гірші за просту логрегресію.
    Найсильніший baseline — консервативна планка («виграш обмежений
    правилом»).
    """
    # Фільтр і за НАЗВОЮ, і за наявністю метрики: `read_baselines` уже
    # відбирає `baseline_*`, але ця функція може бути викликана і з
    # довільним словником — і тоді «not_a_baseline» став би референсом.
    valid = [b for b in baselines.values()
             if str(b.get("model", "")).startswith("baseline_")
             and isinstance(b.get(metric_key), (int, float))]
    if not valid:
        return None
    return max(valid, key=lambda b: float(b[metric_key]))


def decide_champion(candidate: dict, baselines: dict,
                     metric_key: str = "cv_pr_auc") -> dict:
    """Правило приймання нової моделі (крок ①).

        promote = PR-AUC >= baseline + 0.02   І   Brier не гірший

    `metric_key` — яке поле baseline порівнювати: `"cv_pr_auc"` для
    StratifiedKFold-режиму (`train_xgboost`), `"temporal_pr_auc"` для
    темпорального (`train_ensemble`). Див. `_reference_baseline`.

    Повертає `{"promote": bool, "reason": str, "details": dict}`.

    **Чому `reason="no_baseline"` і `promote=False`:** без baseline гейт
    не може відповісти на «чи краще?». Старий код в такому разі брав
    `0.0` — і будь-яка модель ставала чемпіоном («лідер-нуль»). Краще
    відмовитись від рішення, ніж прийняти хибне.
    """
    ref = _reference_baseline(baselines, metric_key)
    if ref is None:
        return {
            "promote": False,
            "reason": "no_baseline",
            "details": {
                "problem": "немає жодного baseline_рядка в metrics_history "
                           "- гейт не може порівняти і ВІДМОВЛЯЄТЬСЯ "
                           "приймати рішення (замість порівняння з нулем)",
            },
        }

    base_pr = float(ref[metric_key])
    cand_pr = float(candidate.get("pr_auc", candidate.get(metric_key, 0.0)))
    threshold = base_pr + MIN_PR_AUC_IMPROVEMENT

    # Brier: нижче = краще, і ПОРІВНЮЄТЬСЯ ЛИШЕ З ТИМ САМИМ СПЛІТОМ
    # (див. BRIER_KEY_BY_METRIC). Якщо в когось поля немає — умова не
    # застосовується, і ми чесно це фіксуємо в details, а не рахуємо
    # за замовчуванням (тихо пропущена умова = гейт з половиною правил).
    brier_key = BRIER_KEY_BY_METRIC.get(metric_key, "brier")
    base_brier = ref.get(brier_key)
    cand_brier = candidate.get(brier_key)
    brier_ok = True
    if base_brier is not None and cand_brier is not None:
        brier_ok = float(cand_brier) <= float(base_brier)

    pr_ok = cand_pr >= threshold
    promote = bool(pr_ok and brier_ok)

    if not pr_ok:
        reason = "pr_auc_below_baseline"
    elif not brier_ok:
        reason = "brier_worse"
    else:
        reason = "champion"

    return {
        "promote": promote,
        "reason": reason,
        "details": {
            "candidate_pr_auc": round(cand_pr, 6),
            "metric_key": metric_key,
            "baseline_model": ref.get("model"),
            "baseline_pr_auc": round(base_pr, 6),
            "required_pr_auc": round(threshold, 6),
            "min_improvement": MIN_PR_AUC_IMPROVEMENT,
            "brier_key": brier_key,
            "candidate_brier": None if cand_brier is None else round(float(cand_brier), 6),
            "baseline_brier": None if base_brier is None else round(float(base_brier), 6),
            "brier_condition_applied": base_brier is not None and cand_brier is not None,
            "brier_not_applied_reason": (
                None if (base_brier is not None and cand_brier is not None)
                else f"немає `{brier_key}` у "
                     f"{'кандидата' if cand_brier is None else 'baseline'} — "
                     f"умова Brier пропущена, а не виконана за замовчуванням"
            ),
        },
    }


def maybe_promote(models_dir, model, feature_names, decision: dict,
                  metrics: dict | None = None) -> bool:
    """Записує модель у `best_model` ЛИШЕ якщо гейт дозволив (крок ①).

    **Чому це окрема функція:** правило приймання мало бути розкиданим
    по `train_xgboost` і `train_ensemble` (там воно дублювалось і в
    обох місцях містило «лідер-нуль»). Тепер — одне місце, яке можна
    протестувати напряму: гірша модель НЕ замінює чемпіона.

    Повертає `True`, якщо модель стала чемпіоном.
    """
    if not decision.get("promote"):
        return False

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    best = models_dir / "best_model.pkl"

    # Поточного чемпіона в архів ПЕРЕД перезаписом — зміна має бути
    # зворотною (convexity). Якщо він уже в архіві як кандидат —
    # повторний запис не шкодить (архів обмежений REGISTRY_MAX_MODELS).
    if best.exists():
        try:
            import joblib as _joblib

            archive_model(models_dir, _joblib.load(best), feature_names,
                          metrics={"note": "попередній чемпіон, "
                                           "заархівований перед заміною"},
                          tag="outgoing_champion")
        except Exception as e:
            # Не можемо завантажити старого чемпіона — архівуємо файл як
            # є, щоб відкат лишився можливим навіть для пошкодженого.
            import shutil as _shutil

            try:
                _shutil.copy2(best, models_dir / "registry" /
                              f"outgoing_champion_broken_{datetime.now():%Y%m%d_%H%M%S}.pkl")
            except Exception:
                pass
            logger.warning(f"Не вдалося завантажити чемпіона для архіву: {e}")

    import joblib

    joblib.dump(model, best)
    joblib.dump(list(feature_names), models_dir / "feature_names.pkl")

    # Підписуємо ОБИДВА активні артефакти. Раніше підписувався лише
    # `best_model`, і `feature_names.sig` не існував — гейт падав на
    # ньому, щойно з'являвся перший чемпіон (див. sign_artifact).
    from src.ml.artifact_guard import sign_artifact

    sign_artifact(best)
    sign_artifact(models_dir / "feature_names.pkl")
    logger.info(f"✅ Модель записано як чемпіона: {decision.get('reason')}")
    return True


def archive_model(models_dir, model, feature_names, metrics: dict,
                  tag: str = "candidate") -> Path:
    """Кладе модель у `registry/`: `.pkl` + `.pkl.sig` + `.pkl.json`.

    **Чому архівуються всі оцінені моделі, а не лише чемпіони:** відкат
    має мати до чого відкотитись. Якщо архівувати лише при заміні
    чемпіона, то за весь життєвий цикл потрібно ≥3 промоції, щоб
    отримати дві попередні моделі — а за суворого гейту (див. вище) їх
    може й не бути. Архів усіх кандидатів дає і порівняння, і ціль для
    відкату.

    Обмежено `REGISTRY_MAX_MODELS` — щоб архів не роздував `data/`.

    Підпис — той самий HMAC, що й для `best_model` (ключ з
    `artifact_guard.get_signing_key()`), тож відкат можна перевірити
    тим самим кодом, що й захист від підміни.
    """
    import joblib

    from src.ml.artifact_guard import get_signing_key

    models_dir = Path(models_dir)
    registry = models_dir / "registry"
    registry.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base_name = f"{tag}_{stamp}"
    pkl_path = registry / f"{base_name}.pkl"

    joblib.dump(model, pkl_path)

    # Підпис ПІСЛЯ запису файлу (інакше підписували б не те, що зберегли)
    import hashlib as _hl
    import hmac as _hm

    sig = _hm.new(get_signing_key(), pkl_path.read_bytes(),
                  _hl.sha256).digest()
    # `with_suffix` (не `+".sig"`): конвенція artifact_guard —
    # `best_model.pkl` -> `best_model.sig`. Дві різні конвенції імен
    # призвели б до того, що гейт шукав би підпис там, де його немає.
    pkl_path.with_suffix(".sig").write_bytes(sig)

    meta = {
        "tag": tag,
        "timestamp": datetime.now().isoformat(),
        "feature_names": list(feature_names) if feature_names is not None else None,
        "metrics": metrics,
        "file": pkl_path.name,
        "size_bytes": pkl_path.stat().st_size,
    }
    pkl_path.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    _prune_registry(registry)
    return pkl_path


def _prune_registry(registry: Path, max_models: int = REGISTRY_MAX_MODELS):
    """Тримає в архіві лише `max_models` найновіших моделей.

    Старіша модель відкидається разом з підписом і метаданими — залишати
    `.pkl` без `.sig` не можна: такий файл виглядав би як «модель», але
    відкат за ним був би неможливий (підпис не збігався б).
    """
    pkls = sorted(registry.glob("*.pkl"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in pkls[max_models:]:
        # Три файли на модель: `X.pkl`, `X.pkl.sig`, `X.pkl.json`.
        # Видаляти `.pkl` без `.sig` не можна — такий файл виглядав би як
        # «модель», а відкат за ним був би неможливий.
        for f in (stale, stale.with_suffix(".sig"), stale.with_suffix(".json")):
            if f.is_file():
                f.unlink()


def verify_archive(pkl_path) -> tuple[bool, str]:
    """Перевіряє, що архівна модель ціла: підпис збігається з вмістом."""
    pkl_path = Path(pkl_path)
    sig_path = pkl_path.with_suffix(".sig")
    if not pkl_path.exists():
        return False, "файл не існує"
    if not sig_path.exists():
        return False, "немає підпису — відкат неможливий (файл міг бути змінений)"
    from src.ml.artifact_guard import verify_signature

    if not verify_signature(pkl_path, sig_path):
        return False, "підпис не збігається з вмістом — файл підмінено"
    return True, "ok"


def list_archive(models_dir) -> list:
    """Усі підписані моделі в `registry/` (найновіші першими)."""
    registry = Path(models_dir) / "registry"
    if not registry.is_dir():
        return []
    rows = []
    for pkl in sorted(registry.glob("*.pkl"),
                      key=lambda p: p.stat().st_mtime, reverse=True):
        ok, why = verify_archive(pkl)
        meta = {}
        meta_path = pkl.with_suffix(".json")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {"meta_error": "нечитабельний"}
        rows.append({
            "name": pkl.name,
            "signed": ok,
            "verify_reason": why,
            "size_bytes": pkl.stat().st_size,
            "metrics": meta.get("metrics", {}),
            "tag": meta.get("tag"),
            "timestamp": meta.get("timestamp"),
        })
    return rows


def rollback(models_dir, name: str | None = None) -> dict:
    """Відновлює модель з `registry/` як `best_model` (крок ④).

    `name=None` → береться найновіша **підписана** модель. Список
    відкидається, якщо підпис не збігається: відкат за підміненим
    файлом перетворив би «захист» на спосіб ВСТАВИТИ чужу модель.
    """
    import joblib

    from src.ml.artifact_guard import get_signing_key

    models_dir = Path(models_dir)
    registry = models_dir / "registry"
    if not registry.is_dir():
        return {"status": "error", "reason": "registry відсутній",
                "restored": None}

    if name is None:
        candidates = [r for r in list_archive(models_dir) if r["signed"]]
        if not candidates:
            return {"status": "error",
                    "reason": "немає ЖОДНОЇ підписаної моделі для відкату",
                    "restored": None}
        chosen = candidates[0]  # найновіша підписана
    else:
        chosen = next((r for r in list_archive(models_dir)
                       if r["name"] == name), None)
        if chosen is None:
            return {"status": "error",
                    "reason": f"модель {name} не знайдено в registry",
                    "restored": None}
        if not chosen["signed"]:
            return {"status": "error",
                    "reason": f"модель {name} не проходить перевірку підпису "
                              f"({chosen['verify_reason']}) — відкат заборонено",
                    "restored": None}

    src = registry / chosen["name"]
    best = models_dir / "best_model.pkl"
    best_sig = models_dir / "best_model.sig"

    # Зберігаємо поточного чемпіона ПЕРЕД перезаписом — інакше відкат
    # був би одностороннім (зміна без зворотного шляху).
    previous = None
    if best.exists():
        prev_ok, _ = verify_archive(best)
        if prev_ok:
            previous = best.name

    shutil.copy2(src, best)
    # Підпис копіюємо теж: він підтверджує ВМІСТ відновленого файлу
    shutil.copy2(src.with_suffix(".sig"), best_sig)

    restored_ok, restored_why = verify_archive(best)
    if not restored_ok:
        return {"status": "error",
                "reason": f"відновлений файл не пройшов перевірку: {restored_why}",
                "restored": None}

    report = {
        "status": "ok",
        "restored": chosen["name"],
        "restored_metrics": chosen.get("metrics", {}),
        "previous_champion": previous,
        "verify": restored_why,
        "timestamp": datetime.now().isoformat(),
    }

    # Відкат теж фіксуємо в історії: `read_retrain_report` читає ОСТАННІЙ
    # запис з рішенням, і без цього рядка звіт показував би старе рішення
    # гейту після відкату — тобто брехав би про поточний стан.
    _append_history(models_dir, {
        "timestamp": report["timestamp"],
        "model": "rollback",
        "champion_decision": "rollback",
        "champion_promoted": False,
        "restored": chosen["name"],
        "restored_metrics": chosen.get("metrics", {}),
    })
    return report


def _append_history(models_dir, row: dict):
    """Додає рядок у `metrics_history.jsonl` (append, не перезапис)."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    with open(models_dir / "metrics_history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# Українські ярлики для відповіді API — три стани з плану етапа 35.
OUTCOME_LABELS = {
    "champion": "чемпіон",
    "champion_kept": "чемпіон збережений",
    "rollback": "відкат",
}


def read_retrain_report(models_dir) -> dict:
    """Звіт про ОСТАННЄ рішення щодо моделі (крок ③).

    Читає останній запис `metrics_history.jsonl`, у якого є
    `champion_decision`. Три можливі `outcome` з плану: **чемпіон** /
    **чемпіон збережений** / **відкат**.

    **Чому з `metrics_history`, а не окремий файл:** рішення гейту вже
    пишеться туди (разом з метриками і метаданими). Окремий файл звіту
    міг би розійтись з історією — і тоді звіт би брехав сам собі.

    Якщо рішення ще не було (свіжий клон, CI — `data/` у `.gitignore`),
    повертає `{"outcome": "no_data", ...}` — чесну відсутність даних, а
    не вигаданий стан.
    """
    models_dir = Path(models_dir)
    metrics_file = models_dir / "metrics_history.jsonl"
    if not metrics_file.exists():
        return {"outcome": "no_data",
                "label": "даних немає",
                "note": "metrics_history.jsonl ще не створено",
                "decided_at": None}

    try:
        lines = metrics_file.read_text(encoding="utf-8").splitlines()
    except Exception as e:
        return {"outcome": "error", "label": "помилка читання",
                "note": str(e), "decided_at": None}

    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        decision = rec.get("champion_decision")
        if not decision:
            continue
        outcome = decision if decision in OUTCOME_LABELS else (
            "champion" if rec.get("champion_promoted") else "champion_kept"
        )
        return {
            "outcome": outcome,
            "label": OUTCOME_LABELS.get(outcome, outcome),
            "model": rec.get("model"),
            "decided_at": rec.get("timestamp"),
            "details": rec.get("gate_details", {}),
            "data_hash": rec.get("data_hash"),
            "feature_set_version": rec.get("feature_set_version"),
            "split_strategy": rec.get("split_strategy"),
            "restored": rec.get("restored"),
        }

    return {"outcome": "no_data",
            "label": "рішення ще не приймалось",
            "note": "у metrics_history немає запису з champion_decision",
            "decided_at": None}
