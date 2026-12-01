"""Нормалізація URL перед обчисленням ключа (етап 21 PLAN_64).

Навіщо: `id` хакатону/проєкту — це `uuid5(NAMESPACE_URL, url)`. Якщо той самий
об'єкт прийде як `http://x.devpost.com`, `https://x.devpost.com/` або
`https://x.devpost.com/?utm_source=twitter`, ключі будуть **різними** →
дублікат у базі. Тому спершу зводимо URL до канонічної форми, і лише потім
обчислюємо `id`.

Нормалізація (у порядку):

1. прибираємо пробіли по краях і фрагмент (`#...`);
2. `http` → `https`; схема й хост — у нижній регістр; прибираємо дефолтний порт;
3. **трекінг-параметри** → видаляємо (`utm_*`, `fbclid`, `gclid`, …); решту
   параметрів **зберігаємо і сортуємо** (порядок не має значення для ключа);
4. **завершальний `/` у шляху** → прибираємо (`/a/` → `/a`), бо
   `https://x.devpost.com/project/` і `https://x.devpost.com/project` — той самий
   об'єкт. **Корінь зберігає слеш** (`https://x.devpost.com` →
   `https://x.devpost.com/`), бо саме в такій формі Devpost віддає свої
   хакатони (виміряно 2026-12-01: **87/87** кореневих URL мають слеш,
   **0/2519** URLів проєктів зі шляхом — ні).

**Чому саме так, а не «прибрати слеш скрізь»:** `id` — це
`uuid5(normalize_url(url))`, а `UPDATE`-колонки-`PRIMARY KEY` і `DELETE`
**падають** у цій збірці DuckDB 1.5.6 (див. `docs/DATA_CONTRACT.md` §5:
«Attempting to dereference an optional pointer that is not set»). Тобто
переключити вже збережений ключ неможливо. Обравши канонічну форму, що
збігається з тим, що вже в базі, ми отримуємо **нульову мутацію даних**:
`normalize_url(stored) == stored` для кожного з 2606 наявних рядків, жоден
`id` не змінюється, відкат — простий revert коду. Цей інваріант перевіряє
`verify_url_keys()` і юніт-тести.

Що НЕ робимо (свідомо): не чіпаємо шлях (регистрочутливий), не прибираємо
функціональні параметри (`page`, `tab`, `id`…) — лише відомі трекінгові.

`entity_id()` — єдине місце, де URL стає ключем: обидва запису в базу
(оркестратор) і міграція нормалізації використовують його, тому джерело
правди одне.
"""
import re
import uuid
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# Трекінгові параметри. Лише явно відомі: загальні на кшталт `ref`/`source`
# можуть бути функціональними, тому їх НЕ чіпаємо (краще лишити дублікат за
# ключем, ніж зламати робочий параметр).
_TRACKING_PARAMS = {
    "fbclid", "gclid", "dclid", "msclkid", "yclid", "twclid", "ttclid",
    "igshid", "mc_cid", "mc_eid", "_ga", "_gl", "_hsenc", "_hsmi",
    "wickedid", "oly_enc_id", "oly_anon_id", "vero_id", "ref_src", "ref_url",
    "spm", "scm", "ncid", "cmpid", "cid", "mkt_tok",
}
_TRACKING_PREFIXES = ("utm_", "hsa_", "pk_", "mtm_", "piwik_", "matomo_")

_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def _is_tracking(name: str) -> bool:
    lowered = name.lower()
    return lowered in _TRACKING_PARAMS or lowered.startswith(_TRACKING_PREFIXES)


def normalize_url(url) -> str:
    """Повертає канонічний вигляд URL. Ідемпотентна: `f(f(x)) == f(x)`.

    Порожнє/не-URL значення повертається як є — це не наш ключ, а відсутність
    даних, і вигадувати тут нічого не треба.
    """
    if not url or not isinstance(url, str):
        return url if url is None else ""

    text = url.strip()
    if not text or not _SCHEME_RE.match(text):
        # Відносний шлях або не-URL: не нормалізуємо, не вигадуємо
        return text

    parts = urlsplit(text)

    # 2) Схема і хост
    scheme = "https" if parts.scheme.lower() in ("http", "https") else parts.scheme.lower()
    netloc = parts.netloc.lower()
    if netloc.endswith(":80") and scheme == "http":
        netloc = netloc[: -len(":80")]
    if netloc.endswith(":443") and scheme == "https":
        netloc = netloc[: -len(":443")]

    # 3) Параметри: викидаємо трекінг, решту сортуємо для стабільності ключа
    kept = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if not _is_tracking(k)]
    query = urlencode(sorted(kept))

    # 4) Шлях без завершального слеша. Порожній шлях (корінь) -> "/", бо саме
    #    в такій формі дані вже лежать у базі (див. докстрінг: 87/87 зі слешем).
    path = parts.path.rstrip("/") or "/"

    # 1) Фрагмент не входить до ідентичності ресурсу
    return urlunsplit((scheme, netloc, path, query, ""))


def entity_id(url, fallback: str = "") -> str:
    """Стабільний UUID5-ключ об'єкта з нормалізованого URL.

    `fallback` — що робити, якщо URL немає (напр. проєкт без посилання):
    тоді ключ обчислюється з назви + хакатону, як і раніше. Порожній
    fallback теж не вигадуємо — повертаємо порожній рядок, щоб INSERT
    не створив рядок з хитким ключем.
    """
    normalized = normalize_url(url)
    seed = normalized if normalized else fallback
    if not seed:
        return ""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def verify_url_keys(con) -> dict:
    """Перевіряє інваріанти ключів URL (етап 21 PLAN_64). Нічого не мутує.

    ТРИ перевірки:

    1. **Канонічність** — `normalize_url(stored) == stored` для кожного рядка.
       Якщо ні, то обчислені `uuid5` розійдуться зі збереженими, і наступний
       скрейп створить дублікат замість оновлення.
    2. **Унікальність `id`** — PK, але перевіряємо свідомо.
    3. **Дублікати за URL** — два різні `id` на один ресурс.

    ЧОМУ ЦЕ ЛИШЕ ПЕРЕВІРКА, А НЕ ВИПРАВЛЕННЯ: у цій збірці DuckDB 1.5.6
    `UPDATE` колонки-`PRIMARY KEY` і `DELETE` падають з внутрішньою помилкою
    «Attempting to dereference an optional pointer that is not set» і
    **інвалідизують усе з'єднання** (виміряно на копії виробничої БД,
    етап 21). Тобто переключити ключ або видалити дублікат на місці неможливо.

    Тому канонічна форма обрана так, щоб порушення не виникали (див.
    `normalize_url`), а ця функція робить порушення **помітним**, а не
    мовчки переписаним. Відомий відсутній випадок: якщо порушення таки
    з'явиться — відкат це перебудова таблиці за зразком
    `src/db.py::reset_training_tables` (`CREATE OR REPLACE` + повторне
    застосування міграцій), бо звичайний `DELETE` тут не працює.
    """
    result = {}
    for table, url_col, id_col in (("hackathons", "url", "id"),
                                   ("projects", "project_url", "id")):
        rows = con.execute(f"SELECT {id_col}, {url_col} FROM {table}").fetchall()
        noncanonical = [(rid, u) for rid, u in rows
                        if u and isinstance(u, str) and normalize_url(u) != u]
        seen_ids: set = set()
        dup_ids = 0
        by_url: dict = {}
        dup_urls = 0
        for rid, u in rows:
            if rid in seen_ids:
                dup_ids += 1
            seen_ids.add(rid)
            key = normalize_url(u) if isinstance(u, str) else u
            if key in by_url:
                dup_urls += 1
            else:
                by_url[key] = rid

        result[table] = {
            "rows": len(rows),
            "noncanonical": len(noncanonical),
            "noncanonical_samples": noncanonical[:3],
            "duplicate_ids": dup_ids,
            "duplicate_urls": dup_urls,
            "ok": not noncanonical and dup_ids == 0 and dup_urls == 0,
        }

    if any(not v["ok"] for v in result.values()):
        from src.logger import logger

        for table, v in result.items():
            if not v["ok"]:
                logger.error(
                    f"⚠️ URL-ключі {table}: неканонічних {v['noncanonical']}, "
                    f"дублікатів id {v['duplicate_ids']}, дублікатів url "
                    f"{v['duplicate_urls']}. Приклади: {v['noncanonical_samples']}. "
                    f"Виправлення на місці неможливе (баг DuckDB 1.5.6: "
                    f"DELETE/UPDATE PK) — потрібна перебудова таблиці."
                )
    return result
