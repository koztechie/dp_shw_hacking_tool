"""Збір метрик GitHub API з чесною NULL-семантикою (етап 24 PLAN_64).

Головне правило — **«відсутнє ≠ нуль»** (те саме, що й у етапі 19 для цін):
`0` для `readme_length` означає «README порожній», а НЕ «не знято». Раніше
невдача (403/404/ліміт) повертала нулі, і в базу потрапляла **хибна ознака**:
модель бачила «нуль зірок / нуль комітів» там, де насправді немає даних.

Тепер невдача → `None` + `null_reason` (причина), а `0` залишається лише
для справжніх нулів (репозиторій без README, без зірок, без комітів за 48 год).

Причини (`projects.github_null_reason`):

    no_url          github_url відсутній — репозиторію немає взагалі
    invalid_url     URL є, але owner/repo видобути не вдалося
    not_found       404 — репозиторій видалено/приватний/перейменовано
    rate_limited    403/429 — ліміт запитів GitHub API
    forbidden       403 з іншої причини (політика/офлайн-форк)
    fetch_error     мережа або непередбачена відповідь

**Токен:** читається з `SETTINGS.github_token` (pydantic-settings читає `.env`).
Раніше тут було `os.getenv("GITHUB_TOKEN")`, яке завжди порожнє — `.env`
завантажує лише pydantic, а `os.getenv` його не бачить. Через це API працював
анонімно (60 запитів/год замість 5000) і майбутні метрики були нулями.
"""
import base64
import re
from datetime import datetime, timedelta, timezone

import httpx

from config.settings import SETTINGS
from src.logger import logger

# Токен з `.env` через Settings, а НЕ через os.getenv (див. докстрінг).
GITHUB_TOKEN = SETTINGS.github_token or None

REASON_NO_URL = "no_url"
REASON_INVALID_URL = "invalid_url"
REASON_NOT_FOUND = "not_found"
REASON_RATE_LIMITED = "rate_limited"
REASON_FORBIDDEN = "forbidden"
REASON_FETCH_ERROR = "fetch_error"
REASON_DETAIL_UNAVAILABLE = "detail_unavailable"

# Тимчасові причини: запит не вдався, але це не відповідь про репозиторій.
# У такому разі відомі метрики ЛИШАЄМО («не знято» ≠ «нуль»), бо наступна
# спроба їх отримає. Протилежне — `no_url` / `not_found` / `invalid_url`:
# це відповідь, і там ми пишемо чесні NULL.
TRANSIENT_REASONS = frozenset({
    REASON_RATE_LIMITED, REASON_FORBIDDEN, REASON_FETCH_ERROR,
    REASON_DETAIL_UNAVAILABLE,
})

_HEADERS = {
    "Accept": "application/vnd.github.v3+json",
    "User-Agent": "DP-SHW-Hacking-Tool",
}


def _empty(reason: str) -> dict:
    """Повний набір метрик = None + причина. Жодного вигаданого нуля."""
    return {
        "readme_length": None,
        "commit_count_48h": None,
        "github_stars": None,
        "repo_size": None,
        "repo_issues": None,
        "null_reason": reason,
    }


def _reason_for_status(status: int) -> str:
    if status == 404:
        return REASON_NOT_FOUND
    if status == 429:
        return REASON_RATE_LIMITED
    if status == 403:
        return REASON_RATE_LIMITED
    return REASON_FETCH_ERROR


def _get(url: str, headers: dict):
    """GET зі слідуванням редиректам.

    **Важливо:** GitHub віддає `301` для перейменованих/переміщених
    репозиторіїв, а `httpx.get` за замовчуванням за редиректами НЕ йде.
    Без цього 301 читався б як помилка — і (етап 24) один-єдиний
    перейменований репозиторій зупиняв цілий прогін перерахунку.
    """
    return httpx.get(url, headers=headers, timeout=10.0, follow_redirects=True)


def get_github_metrics(github_url: str) -> dict:
    """Метрики репозиторію або `None`-и з `null_reason`.

    Повертає ЗАВЖДИ повний набір ключів (ніколи `{}`), щоб викликавці не
    вгадували, які поля можуть бути відсутні.
    """
    if not github_url or "github.com" not in github_url:
        return _empty(REASON_NO_URL)

    try:
        clean_url = github_url.rstrip("/").replace(".git", "")
        match = re.search(r"github\.com/([^/]+)/([^/]+)", clean_url)
        if not match:
            return _empty(REASON_INVALID_URL)

        owner = match.group(1)
        # Захист від посилань на підпапки: беремо лише першу частину назви репо
        repo = match.group(2).split("/")[0]

        headers = dict(_HEADERS)
        if GITHUB_TOKEN:
            headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

        # ── 0. Загальна інформація про репо: зірки, розмір, інші проблеми.
        # Це ОДИН запит на три метрики раніше розкиданих по функції; він же
        # вирішує, чи взагалі репозиторій існує (404/403/ліміт).
        try:
            r_info = _get(f"https://api.github.com/repos/{owner}/{repo}", headers)
        except Exception as e:
            logger.warning(f"GitHub API недоступний для {owner}/{repo}: {e}")
            return _empty(REASON_FETCH_ERROR)

        if r_info.status_code != 200:
            # Діагностика 403 (крок ② етапа): три РІЗНІ ситуації, які раніше
            # зводились до одного слова «ліміт».
            #   - первинний ліміт: `X-RateLimit-Remaining: 0`
            #   - вторинний (абуз) ліміт: у тілі є «secondary rate limit»
            #     — він спрацьовує задовго до 5000/год (виміряно: 403 після
            #     ~93 запитів/хв, коли первинний ліміт ще мав 4185 із 5000)
            #   - інше 403 (політика/доступ) -> `forbidden`
            reason = _reason_for_status(r_info.status_code)
            if r_info.status_code in (403, 429):
                body = (r_info.text or "").lower()
                if r_info.headers.get("x-ratelimit-remaining") == "0":
                    reason = REASON_RATE_LIMITED
                elif "secondary rate limit" in body or "abuse" in body:
                    reason = REASON_RATE_LIMITED
                elif r_info.status_code == 403:
                    reason = REASON_FORBIDDEN
            logger.warning(
                f"GitHub API {r_info.status_code} для {owner}/{repo} -> метрики NULL "
                f"(причина: {reason}); тіло: {(r_info.text or '')[:160]!r}"
            )
            return _empty(reason)

        data = r_info.json()
        # Успіх: `0` тут ЛЕГІТИМНИЙ (репо без зірок/проблем) — це не «невідомо».
        metrics = {
            "readme_length": None,       # ще не знято — запит нижче
            "commit_count_48h": None,
            "github_stars": data.get("stargazers_count", 0),
            "repo_size": data.get("size", 0),
            "repo_issues": data.get("open_issues_count", 0),
            "null_reason": None,
        }
        # Причини відмови ПІДЗАПИТІВ (readme/commits): підсумовуємо, а не
        # вгадуємо. Раніше тут стояло безумовне `null_reason = rate_limited`,
        # і `409 Git Repository is empty` (комітів немає — це СПРАВЖНІЙ нуль!)
        # позначалось як ліміт, через що відмовлявся запис увесь набір метрик.
        sub_failures: list[str] = []

        # ── 1. README
        try:
            r = _get(f"https://api.github.com/repos/{owner}/{repo}/readme", headers)
            if r.status_code == 200:
                content = r.json().get("content", "")
                if content:
                    decoded = base64.b64decode(content).decode("utf-8", errors="ignore")
                    metrics["readme_length"] = len(decoded)
                else:
                    # Репозиторій є, але README порожній — це СПРАВЖНІЙ нуль
                    metrics["readme_length"] = 0
            elif r.status_code == 404:
                # README немає — також справжній нуль, а не «невідомо»
                metrics["readme_length"] = 0
            else:
                sub_failures.append(_reason_for_status(r.status_code))
                logger.warning(
                    f"README не знято для {owner}/{repo}: HTTP {r.status_code}"
                )
        except Exception as e:
            sub_failures.append(REASON_FETCH_ERROR)
            logger.warning(f"Не вдалося зчитати README для {owner}/{repo}: {e}")

        # ── 2. Коміти за останні 48 годин
        try:
            r2 = _get(f"https://api.github.com/repos/{owner}/{repo}/commits?per_page=30", headers)
            if r2.status_code == 200:
                cutoff = datetime.now(timezone.utc) - timedelta(hours=48)
                commits = r2.json()
                recent = [
                    c for c in commits
                    if datetime.fromisoformat(
                        c["commit"]["committer"]["date"].replace("Z", "+00:00")
                    ).timestamp() > cutoff.timestamp()
                ]
                # СПРАВЖНІЙ нуль: репозиторій є, але комітів за 48 год немає
                metrics["commit_count_48h"] = len(recent)
            elif r2.status_code == 409:
                # 409 Git Repository is empty -> комітів немає. Це ВІДПОВІДЬ,
                # а не збій і не ліміт: без цієї гілки `409` позначався б як
                # ліміт і відмовляв запис усього набору метрик.
                metrics["commit_count_48h"] = 0
            else:
                sub_failures.append(_reason_for_status(r2.status_code))
                logger.warning(
                    f"Коміти не знято для {owner}/{repo}: HTTP {r2.status_code}"
                )
        except Exception as e:
            sub_failures.append(REASON_FETCH_ERROR)
            logger.warning(f"Не вдалося зчитати коміти для {owner}/{repo}: {e}")

        # Причина відмови — від ПІДЗАПИТІВ, а не вигадана: перша зафіксована.
        if sub_failures:
            metrics["null_reason"] = sub_failures[0]

        return metrics

    except Exception as e:
        logger.error(f"Помилка збору GitHub-метрик для {github_url}: {e}")
        return _empty(REASON_FETCH_ERROR)


if __name__ == "__main__":
    import json

    test_repo = "https://github.com/psf/requests"
    print(f"🔄 Тестуємо збір метрик для: '{test_repo}'")
    print(f"   токен: {'встановлено' if GITHUB_TOKEN else 'НЕМАЄ (анонімний ліміт 60/год)'}")
    print(json.dumps(get_github_metrics(test_repo), indent=2, ensure_ascii=False))
