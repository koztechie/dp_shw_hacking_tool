#!/usr/bin/env python3
"""Верифікація артефактів моделі (етап 27 PLAN_64).

Викликається в `scripts/check.sh` (перевірка **перед** розгортанням) і
дублюється в `/health` (діагностика вже розгорнутого сервісу) — обидва
використовують той самий код з `src/ml/artifact_guard.py`.

    venv/bin/python scripts/verify_models.py            # звіт + exit-код
    venv/bin/python scripts/verify_models.py --json     # для програм
    venv/bin/python scripts/verify_models.py --require-model  # модель ОБОВ'ЯЗКОВА
    venv/bin/python scripts/verify_models.py --write-manifest  # оновити registry/MANIFEST.md

Exit-коди:
    0  стан `ok` або `absent` (артефактів немає — плановий стан до етапа 31)
    1  стан `invalid` — артефакт Є, але битий/підмінений/без підпису

**Чому `absent` не фейлить:** ховати відсутність моделі за червоний гейт
було б хибним «здоров'ям» — сервіс працює, просто не вміє прогнозування
(етап 31 його навчить). А **наявний, але битий** артефакт — це саме той
стресор «тест залив прод», який має валити гейт.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _models_dir() -> Path:
    from config.settings import SETTINGS

    return Path(SETTINGS.models_dir)


def render_report(result: dict, registry: list) -> str:
    lines = ["════ Верифікація артефактів моделі (етап 27) ════"]
    lines.append(f"Стан: {result['status'].upper()}")
    for name, a in result["artifacts"].items():
        if not a["exists"]:
            lines.append(f"  {name:20s} — відсутній")
            continue
        lines.append(
            f"  {name:20s} — {a['size']:>9} байт, підпис={a['signature']}, "
            f"завантажується={a['loadable']}"
            + (f" ({a['detail']})" if a.get("detail") else "")
        )
    # `absent` — не проблема, а плановий стан: окремий рядок уже показав
    # «відсутній». Дублювати його червоним ❌ було б хибним сигналом.
    if result["status"] == "invalid":
        for problem in result["problems"]:
            lines.append(f"  ❌ {problem}")

    if registry:
        lines.append(f"\nregistry/ — {len(registry)} архівних моделей (інформаційно):")
        for row in registry:
            mark = "✓" if row["loadable"] else "✗"
            lines.append(
                f"  {mark} {row['name'][:56]:58s} {row['size']:>9} байт"
                + (f"\n      {row['reason']}" if row["reason"] else "")
            )
    return "\n".join(lines)


def write_manifest(result: dict, registry: list, path: Path) -> str:
    """Оновлює `registry/MANIFEST.md` — індекс єдиного сховища моделей."""
    lines = [
        "# Маніфест `registry/` — єдине сховище артефактів моделі",
        "",
        "Згенеровано: `scripts/verify_models.py --write-manifest` "
        f"(стан активної пари: **{result['status']}**).",
        "",
        "## Політика",
        "",
        "- **`registry/`** — архів усіх навчальних прогонів (версія, дата, метрики).",
        "  Тут нічого не перезаписується: кожна модель отримує унікальну назву.",
        "- **`../best_model.pkl` + `../feature_names.pkl`** — АКТИВНА пара,",
        "  яку читає `src/ml/predictor.py`. Її перевіряє `scripts/verify_models.py`",
        "  (розмір > 1 КБ, HMAC-підпис, `joblib.load`, непорожні `feature_names`).",
        "- Кандидат потрапляє в активну пару лише після проходження верифікації —",
        "  саме це і є захист від стресора «тест залив прод».",
        "",
        "## Активна пара",
        "",
        "| Артефакт | Стан |",
        "|---|---|",
    ]
    for name, a in result["artifacts"].items():
        if not a["exists"]:
            state = "відсутній (етап 31 ще не навчав)"
        else:
            state = (f"{a['size']} байт, підпис={a['signature']}, "
                     f"load={a['loadable']}")
        lines.append(f"| `{name}` | {state} |")

    lines += [
        "",
        f"## Архівні моделі ({len(registry)})",
        "",
        "| Модель | Розмір | Завантажується | Причина |",
        "|---|---:|:---:|---|",
    ]
    for row in registry:
        lines.append(
            f"| `{row['name']}` | {row['size']} | "
            f"{'так' if row['loadable'] else '**ні**'} | "
            f"{row['reason'] or '—'} |"
        )
    lines += [
        "",
        "> **Чому частина архівних моделей не вантажиться** (виміряно 2026-12-02):",
        "> `src/ml/pytorch_model.py` було видалено в коміті `5ceca89` (рефакторинг),",
        "> тож 6 `AutoML_Stacking_Focal_Loss_PyTorch` посилаються на неіснуючий модуль;",
        "> `Antifragile_SoftVoting_RF_XGB` натомість залежить від `sklearn.frozen`,",
        "> якого немає в `sklearn==1.4.2` (lock), бо модель збережено sklearn 1.9.0.",
        "> Це дефект **відтворюваності навчання**, а не розгортання — він не",
        "> блокує активну пару. Виправляти на етапах 31/35 (навчання і гейт",
        "> чемпіона), а не тут.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", action="store_true", help="вивід у JSON")
    parser.add_argument("--require-model", action="store_true",
                        help="стан `absent` теж вважати помилкою (exit 1)")
    parser.add_argument("--write-manifest", action="store_true",
                        help="оновити registry/MANIFEST.md")
    args = parser.parse_args()

    from src.ml.artifact_guard import verify_active_artifacts, verify_registry

    models_dir = _models_dir()
    result = verify_active_artifacts(models_dir)
    registry = verify_registry(models_dir)

    if args.write_manifest:
        out = write_manifest(result, registry, models_dir / "registry" / "MANIFEST.md")
        print(f"✅ Маніфест записано: {out}")

    if args.json:
        print(json.dumps({"active": result, "registry": registry},
                         ensure_ascii=False, indent=2))
    else:
        print(render_report(result, registry))

    if result["status"] == "invalid":
        return 1
    if result["status"] == "absent" and args.require_model:
        print("❌ --require-model: активної моделі немає.")
        return 1
    if result["status"] == "absent":
        print("ℹ️ Активної моделі немає — це плановий стан до етапа 31, "
              "не дефект розгортання.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
