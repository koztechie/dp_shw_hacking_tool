"""Верифікація артефактів моделі — єдине джерело правди (етап 27 PLAN_64).

Навіщо окремий модуль, а не код у `predictor.py`: ту саму перевірку мають
виконувати **три** місця, і вони не мають розійтися:

  1. `scripts/verify_models.py` — гейт у `check.sh` (перевірка ПЕРЕД
     розгортанням, тобто «тест залив прод» навіть не дійде до проду);
  2. `src/api/main.py::/health` — діагностика вже розгорнутого сервісу;
  3. `src/ml/predictor.py` — безпосередньо перед прогнозом.

Стан розрізняється за принципом «відсутнє ≠ нуль» (етапи 19/24):

    absent   артефактів НЕМАЄ — це плановий стан (етап 31 ще не навчив)
             -> exit 0, попередження. Ховати його за 503 було б хибним
                «здоров'ям»: сервіс працює, просто не вміє прогнозувати.
    invalid  артефакт Є, але він битий/підмінений/без підпису
             -> exit 1 ЗАВЖДИ. Саме цей стан ловить стресор
                «тест залив прод»: підмінений файл існує, але не проходить
                жодну з перевірок.
    ok       все валідне -> exit 0.

П'ять перевірок кожної активної одиниці (`best_model.pkl` і
`feature_names.pkl`): існування · розмір > 1 КБ · HMAC-підпис · успішний
`joblib.load` · для `feature_names` — непорожній список.
"""
import hashlib
import hmac
from pathlib import Path

# 0-байтний/31-байтний заглушка — НЕ модель. Поріг 1 КБ: реальні моделі
# у registry важать 0.8–6 МБ, тестові заглушки — одиниці байтів.
#
# АЛЕ для `feature_names.pkl` поріг інший: це ПЕРЕЛІК назв ознак, і
# pickle списку з 19 рядків важить ~300 байт. Застосувати до нього 1 КБ
# означало б завжди «занадто малий» — хибний провал на кожній валідній моделі.
MIN_MODEL_BYTES = 1024
MIN_NAMES_BYTES = 10

ACTIVE_ARTIFACTS = ("best_model.pkl", "feature_names.pkl")


def get_signing_key() -> bytes:
    """Ключ підпису — ЄДИНЕ джерело правди для всього проєкту.

    **Чому `SETTINGS.model_sign_key`, а не `os.getenv` (етап 27):**
    `start.sh` генерує ключ у `.env`, але **не експортує** його в процес, і
    `load_dotenv` ніде не викликається. Тобто `os.getenv("MODEL_SIGN_KEY")`
    локально порожнє, тоді як pydantic-settings читає `.env` — і `SETTINGS`
    ключ бачить. Через це розрив:

      * `train_model.py` підписував із `os.getenv(..., "dev-local-key")` —
        **тихо, відомим за замовчуванням ключем**;
      * верифікація в `predictor` шукала інший ключ;
      * результат: **навіть валідна модель вважалась підміненою**, і
        `predict_win_probability` повертав 0.0 через «невалідний підпис».

    Тепер усі три місця (тренування ×3, гейт, `/health`, прогноз) беруть
    ключ звідси.
    """
    from config.settings import SETTINGS

    key = SETTINGS.model_sign_key
    if not key or key == "dev-local-key":
        raise RuntimeError(
            "🔒 MODEL_SIGN_KEY не встановлений або використовується "
            "дефолтне значення. Він має бути в `.env` або в оточенні "
            "(start.sh генерує його в .env)."
        )
    return key.encode()


def sign_artifact(path: Path | str) -> Path:
    """Підписує артефакт HMAC-SHA256 і повертає шлях до підпису.

    **Чому окрема функція (етап 36):** підписувати треба КОЖЕН активний
    артефакт (`best_model.pkl` **і** `feature_names.pkl`), а раніше місця
    запису робили це вручну для одного файлу — і `feature_names.sig`
    не створювався. Це проявилось лише тепер: поки моделі не було
    (етапи 27–35), `verify_active_artifacts` відповідав `absent` і не
    перевіряв підписи. Як тільки чемпіон з'явився — гейт впав на
    відсутньому `feature_names.sig`.

    Ключ — з ЄДИНОГО джерела (`get_signing_key`), щоб підпис і
    перевірка ніколи не розходились (урок етапа 27).
    """
    import hashlib
    import hmac

    path = Path(path)
    sig = hmac.new(get_signing_key(), path.read_bytes(),
                   hashlib.sha256).digest()
    sig_path = path.with_suffix(".sig")
    sig_path.write_bytes(sig)
    return sig_path


def verify_signature(file_path: Path, sig_path: Path) -> bool:
    """HMAC-SHA256 вмісту проти збереженого підпису. Відсутність = False."""
    if not sig_path.exists():
        return False
    try:
        secret = get_signing_key()
    except RuntimeError:
        # Без ключа ми не можемо ні підтвердити, ні спростувати — це НЕ
        # успіх. Але й не «підміна»: ключ відсутній, а не файл.
        return False
    expected = sig_path.read_bytes()
    computed = hmac.new(secret, file_path.read_bytes(), hashlib.sha256).digest()
    return hmac.compare_digest(expected, computed)


def _verify_one(path: Path) -> dict:
    """Перевірки однієї активної одиниці. `problems` порожній = все гаразд."""
    problems = []
    info = {"path": str(path), "exists": path.exists(),
            "size": path.stat().st_size if path.exists() else 0,
            "signature": None, "loadable": None, "detail": None}

    if not path.exists():
        return {**info, "problems": ["відсутній"]}

    # 1) Розмір: 0/31 байт = заглушка або обрізаний файл.
    #    Поріг залежить від типу одиниці (див. коментарі до констант).
    threshold = (MIN_NAMES_BYTES if path.name == "feature_names.pkl"
                 else MIN_MODEL_BYTES)
    if info["size"] < threshold:
        problems.append(
            f"занадто малий: {info['size']} байт (< {threshold}) — "
            "схоже на тестовий заглушку"
        )

    # 2) HMAC-підпис
    sig_path = path.with_suffix(".sig")
    info["signature"] = "valid" if verify_signature(path, sig_path) else "invalid"
    if info["signature"] == "invalid":
        problems.append(
            f"підпис невалідний або відсутній ({sig_path.name})"
        )

    # 3) Реальне завантаження (pickle/joblib)
    try:
        import warnings

        import joblib

        # Версійний дрейф (модель з sklearn 1.9.0 у середовищі 1.4.2) —
        # це вже причина невідповідності, яку ми фіксуємо в `problems`;
        # повторювати її ще й попередженням sklearn у консолі — лише шум.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obj = joblib.load(path)
        info["loadable"] = True
        if path.name == "feature_names.pkl":
            if not isinstance(obj, (list, tuple)) or not obj:
                problems.append("feature_names не є непорожнім списком")
            else:
                info["detail"] = f"{len(obj)} ознак"
        else:
            info["detail"] = type(obj).__name__
    except Exception as e:
        info["loadable"] = False
        problems.append(f"не завантажується: {type(e).__name__}: {e}")

    return {**info, "problems": problems}


def verify_active_artifacts(models_dir: Path | str) -> dict:
    """Перевіряє активну пару артефактів. Повертає стан + деталі."""
    models_dir = Path(models_dir)
    artifacts = {name: _verify_one(models_dir / name) for name in ACTIVE_ARTIFACTS}

    existing = [a for a in artifacts.values() if a["exists"]]
    if not existing:
        status = "absent"
    elif any(a["problems"] for a in artifacts.values()):
        status = "invalid"
    else:
        status = "ok"

    problems = [
        f"{name}: {'; '.join(a['problems'])}"
        for name, a in artifacts.items() if a["problems"]
    ]
    return {"status": status, "problems": problems, "artifacts": artifacts}


def verify_registry(models_dir: Path | str) -> list:
    """Статус кожної моделі в `registry/` — ІНФОРМАЦІЙНО, не гейтить.

    Це архів навчань, а не активна модель. Він не гейтиться, бо там лежать
    артефакти, зроблені в іншому середовищі (інша версія sklearn, інші
    модулі) — їхня незавантажуваність не є дефектом РОЗГОРТАННЯ, а є
    дефектом відтворюваності навчання (етапи 31/35).
    """
    registry = Path(models_dir) / "registry"
    if not registry.is_dir():
        return []
    rows = []
    for f in sorted(registry.glob("*.pkl")):
        entry = {"name": f.name, "size": f.stat().st_size, "loadable": None,
                 "reason": None}
        try:
            import warnings

            import joblib

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                joblib.load(f)
            entry["loadable"] = True
        except Exception as e:
            entry["loadable"] = False
            entry["reason"] = f"{type(e).__name__}: {e}"
        rows.append(entry)
    return rows
