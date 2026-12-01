#!/usr/bin/env python3
"""Отримання й нормалізація golden-фікстур HTML/JSON (етап 22 PLAN_64).

ЧОМУ це існує: Devpost — зовнішня залежність, і **зміна її розмітки —
найімовірніший збій** у цьому проєкті. Фікстури в `tests/fixtures/` — це
заморожена копія реальної розмітки, на якій працюють тести парсерів: вони
ловлять регресію в НАШОМУ коді. А тест позначений `requires_api`
(`tests/integration/test_live_markup.py`) дивиться на живий Devpost і
лапає саме ЗМІНУ розмітки — тоді як фікстура одна лише своєю присутністю
фіксує, яким був справжній HTML на дату збереження.

ЩО САМЕ виявили перші фікстури (2026-12-01) — чотири мертві селектори:

    `.prize-amount`        -> `#prizes-overview`        (напр. «$ 100,000 in prizes»)
    `.participants-count` -> `a[href$='/participants']` (напр. «Participants (46642)»)
    `.winner-badge`        -> `.entry-badge`            (у галереї: `<aside class="entry-badge">`)
    `#about`               -> `#challenge-description`

Нормалізація (крок ② етапа) — прибрати те, що не має потрапляти в git:

1. **усі `<script>` і `<style>`** — там живуть CSRF-токени, ідентифікатори
   користувачів і 100+ КБ бойлерплейту, який парсери не читають
   (жоден наш селектор не залежить від скриптів — перевіряється нижче);
2. **`<meta name="csrf-token">`** і будь-які `authenticity_token` → `REDACTED`;
3. **email-адреси** → `user@example.com`.

Скрипт виконує ЗВІРКУ перед записом: парсери мають дати **однаковий результат**
на сирому і нормалізованому HTML. Якщо ні — фікстура зіпсована, запису не буде.

Виклик (потрібна мережа; НЕ частина pytest):

    venv/bin/python scripts/fetch_fixtures.py
"""
import json
import re
import sys
from pathlib import Path

import httpx
from bs4 import BeautifulSoup, Comment

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"

# Назва -> (шлях у tests/fixtures/, URL)
SOURCES = [
    # ① Список завершених хакатонів (Devpost API — саме його тягне
    #    hackathon_list_scraper.fetch_ended_hackathons, це JSON)
    ("json/hackathon_list_api.json",
     "https://devpost.com/api/hackathons?status=ended&page=1&per_page=24"),
    # ② Детальна сторінка хакатону: теми, спонсори, критерії, учасники,
    #    приз БЕЗ грошової суми («1 non-cash prize»)
    ("html/hackathon_detail.html",
     "https://urdu-ai-hackathon.devpost.com/"),
    # ③ Детальна сторінка з повними даними: грошовий приз, банер, 8 призів
    ("html/hackathon_detail_rich.html",
     "https://openai.devpost.com/"),
    # ④ Детальна сторінка з іншим форматом (багато спонсорів, 3 критерії)
    ("html/hackathon_detail_alt.html",
     "https://code-fest.devpost.com/"),
    # ⑤ Галерея проєктів (картки без переможців)
    ("html/project_gallery.html",
     "https://urdu-ai-hackathon.devpost.com/project-gallery?page=1"),
    # ⑥ Галерея З переможцями — реальна розмітка бейджа (`aside.entry-badge`)
    ("html/project_gallery_winners.html",
     "https://acshacks.devpost.com/project-gallery?page=1"),
    # ⑦ Галерея з ПОРОЖНІМ результатом (сторінка без карток)
    ("html/project_gallery_empty.html",
     "https://urdu-ai-hackathon.devpost.com/project-gallery?page=2"),
    # ⑧ Сторінка проєкту: переможець спортивного призу, БЕЗ GitHub
    ("html/project_page.html",
     "https://devpost.com/software/flashai-studio"),
    # ⑨ Сторінка проєкту-переможця: GitHub + дві номінації
    ("html/project_page_winner.html",
     "https://devpost.com/software/nadi-ai-health-context-engine"),
    # ⑩ Сторінка проєкту з ПОРОЖНІМИ даними: немає GitHub, немає номінацій
    ("html/project_page_empty.html",
     "https://devpost.com/software/sustainable-mobility-solutions"),
]

_CSRF_META = re.compile(
    r'(<meta\b[^>]*\bname=["\']csrf-token["\'][^>]*\bcontent=["\'])([^"\']*)(["\'])',
    re.IGNORECASE,
)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}")

# Ключі, які ПОРІВНЮЄМО між сирим і нормалізованим HTML: саме те, що
# парсять тести. Ключі `scripts`/`csrf_meta` свідомо НЕ порівнюємо —
# їх нормалізація і має змінити (це і є очищення).
_SEMANTIC_KEYS = (
    "dates",
    "prize", "themes", "sponsors", "judging", "participants", "entries",
    "badges", "titles", "h1", "github", "winner_spans", "built_with",
    "about", "eligibility",
)


def normalize_html(raw: str) -> str:
    """Прибирає скрипти/стилі й токени, зберігаючи розмітку парсерів."""
    soup = BeautifulSoup(raw, "lxml")

    # 1) Скрипти і стилі: токени, персональні дані, бойлерплейт.
    #    ЖОДЕН наш селектор від них не залежить — перевіряє _probe().
    #    ВИМЕНЯННЯ: `<script type="application/ld+json">` — це НЕ код, а
    #    структуровані дані (schema.org), і саме в них лежать `startDate` /
    #    `endDate` хакатону (етап 23). Їх лишаємо: без них фікстура не змогла
    #    б покрити видобуток дат зі сторінки.
    #    Окремо — HTML-КОМЕНТАРІ: умовні коментарі IE (`<!--[if lt IE 9]>`)
    #    містять цілі `<script>` всередині, і `find_all("script")` їх не бачить.
    #    Коментарі не входять ні до тексту (`get_text`), ні до жодного
    #    селектора, тому їх видалення безпечне — і це підтверджує _probe().
    for tag in soup.find_all("script"):
        if (tag.get("type") or "").lower() == "application/ld+json":
            continue
        tag.decompose()
    for tag in soup.find_all("style"):
        tag.decompose()
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()

    # 2) CSRF-токен: `<meta name="csrf-token">` і токени форм
    for meta in soup.find_all("meta", attrs={"name": "csrf-token"}):
        meta["content"] = "REDACTED"
    for tag in soup.find_all("input", attrs={"name": "authenticity_token"}):
        if tag.has_attr("value"):
            tag["value"] = "REDACTED"

    # 3) Email-адреси (контакти організаторів)
    html = str(soup)
    html = _CSRF_META.sub(r"\1REDACTED\3", html)
    html = _EMAIL.sub("user@example.com", html)
    return html


def _probe(html: str, kind: str) -> dict:
    """Ознаки, які реально парсяться — для звірки «сире == нормалізоване»."""
    if kind == "json":
        data = json.loads(html)
        hs = data.get("hackathons", [])
        return {"n": len(hs), "first_title": hs[0].get("title") if hs else None}
    soup = BeautifulSoup(html, "lxml")
    # Дати з JSON-LD (етап 23): саме це джерело дає ISO-дати для хакатонів,
    # які вже випали з API-списку (виміряно: лише 10 із 87 доступні там).
    json_ld = None
    for sc in soup.select('script[type="application/ld+json"]'):
        try:
            data = json.loads(sc.string or "")
        except Exception:
            continue
        if isinstance(data, dict) and "Event" in str(data.get("@type", "")):
            json_ld = (data.get("startDate"), data.get("endDate"))
            break
    return {
        "dates": json_ld,
        "prize": [e.get_text(" ", strip=True) for e in soup.select("#prizes-overview")],
        "themes": [e.get_text(strip=True) for e in soup.select(".theme-label")],
        "sponsors": len(soup.select("img.sponsor_logo_img"))
        or len(soup.select("img[class*='sponsor']")),
        "judging": bool(soup.select_one("#judging-criteria")),
        "participants": [e.get_text(strip=True)
                         for e in soup.select("a[href$='/participants']")],
        "entries": len(soup.select(".software-entry")),
        "badges": len(soup.select(".entry-badge")),
        "titles": [e.get_text(strip=True) for e in soup.select(".software-entry h5")][:8],
        "h1": [e.get_text(strip=True) for e in soup.select("h1")][:2],
        "github": bool(soup.find("a", href=lambda h: h and "github.com" in h)),
        "winner_spans": len(soup.select("span.winner")),
        "built_with": [e.get_text(strip=True) for e in soup.select("#built-with li")][:8],
        "about": len(soup.select("#challenge-description")),
        "eligibility": len(soup.select("#eligibility-list li")),
        "csrf_meta": len(soup.select('meta[name="csrf-token"]')),
        "scripts": len(soup.find_all("script")),
    }


def main() -> int:
    client = httpx.Client(
        timeout=40, follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (compatible; dp-shw-fixtures/1.0)"},
    )
    failures = []

    for rel, url in SOURCES:
        dest = FIXTURES / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            resp = client.get(url)
            resp.raise_for_status()
        except Exception as exc:  # мережа/404 — не валити решту фікстур мовчки
            print(f"❌ {rel}: {type(exc).__name__}: {exc}")
            failures.append(rel)
            continue

        raw = resp.text
        is_json = rel.endswith(".json")
        normalized = raw if is_json else normalize_html(raw)

        # ГАРД: нормалізація не має змінювати те, що парсять тести
        kind = "json" if is_json else "html"
        before = _probe(raw, kind)
        after = _probe(normalized, kind)
        if not is_json:
            lost = {k: (before[k], after[k]) for k in _SEMANTIC_KEYS
                    if before.get(k) != after.get(k)}
            if lost:
                print(f"❌ {rel}: нормалізація ЗМІНИЛА результат парсингу!")
                for k, (b, a) in lost.items():
                    print(f"     {k}: {b!r} -> {a!r}")
                failures.append(rel)
                continue
            # Токенів не лишилось, а сам `<meta>` — лишився (структура)
            body = normalized.lower()
            if 'name="csrf-token"' not in body and "csrf-token" in raw.lower():
                print(f"❌ {rel}: випадково видалено CSRF-`meta` (структура зламана)")
                failures.append(rel)
                continue

        dest.write_text(normalized, encoding="utf-8")
        print(f"✓ {rel:38s} {len(raw):>7} -> {len(normalized):>6} байт")

    print()
    if failures:
        print(f"❌ Не збережено: {failures}")
        return 1
    print(f"✅ Усі {len(SOURCES)} фікстур збережено у {FIXTURES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
