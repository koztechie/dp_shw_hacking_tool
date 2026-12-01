from itertools import islice
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# Гарантуємо правильні шляхи

from src.logger import logger
from src.scraper.hackathon_list_scraper import fetch_ended_hackathons
from src.scraper.hackathon_detail_scraper import scrape_hackathon_detail
from src.scraper.projects_scraper import fetch_hackathon_projects, extract_subdomain
from src.scraper.project_detail_scraper import scrape_project_detail
from src.scraper.github_scraper import get_github_metrics
from src.scraper.period_parser import parse_submission_period_detailed
from src.scraper.url_normalizer import entity_id, normalize_url
from src.analyzer.award_classifier import classify_award
from src.db import get_connection, init_db

STOP_WORDS = ["student", "university", "high school", "internal", "closed"]

# ── Колонки `projects` для `ON CONFLICT (id) DO UPDATE` (етап 21 PLAN_64) ──
#
# БАЗОВІ: приходять зі сторінки СПИСКУ, завжди достовірні → оновлюємо завжди.
_PROJECT_BASE_COLS = (
    "hackathon_id", "title", "description", "likes", "project_url",
)
# ЗБАГАЧЕННЯ: приходять зі сторінки ДЕТАЛЕЙ і з GitHub. Під час збою мережі
# `scrape_project_detail` повертає `{}` — тоді ці значення були б порожні, і
# повторний прогін ЗМІВ би відомі дані на невідомі. Тому оновлюємо їх ЛИШЕ
# коли деталь реально завантажилась. Це те саме правило «невідомо ≠ нуль»
# (етап 19), тільки на записі.
_PROJECT_ENRICH_COLS = (
    "tech_tags", "team_size", "github_url", "demo_url",
    "is_winner", "prize_track", "award_type",      # трійка мітки — лише разом,
    "readme_length", "commit_count_48h",           # щоб is_winner/prize_track/award_type
)                                                   # не розійшлися між собою

_PROJECT_INSERT_COLS = (
    "id", "hackathon_id", "title", "description", "tech_tags",
    "team_size", "likes", "github_url", "demo_url", "is_winner",
    "prize_track", "award_type", "win_score", "readme_length",
    "commit_count_48h", "project_url", "scraped_at",
)


def _project_upsert_sql(detail_ok: bool) -> str:
    """`INSERT ... ON CONFLICT (id) DO UPDATE` для проєктів.

    Дві версії — не дві копії коду: ті самі колонки INSERT, різний набір
    оновлень. `detail_ok=False` означає «сторінку деталей не вдалося
    завантажити» (не «даних немає»), тож збагачення лишається як є.
    """
    update_cols = _PROJECT_BASE_COLS + (_PROJECT_ENRICH_COLS if detail_ok else ())
    assignments = ", ".join(f"{c} = excluded.{c}" for c in update_cols)
    placeholders = ", ".join(["?"] * (len(_PROJECT_INSERT_COLS) - 1)) + ", current_timestamp"
    # `now()`, а НЕ `current_timestamp`: у `DO UPDATE SET` DuckDB трактує
    # `current_timestamp` як ім'я колонки і падає з Binder Error.
    return f"""
        INSERT INTO projects ({", ".join(_PROJECT_INSERT_COLS)})
        VALUES ({placeholders})
        ON CONFLICT (id) DO UPDATE SET {assignments}, scraped_at = now()
    """


# Готові запити: будуємо один раз, а не на кожен проєкт
_PROJECT_UPSERT = {True: _project_upsert_sql(True), False: _project_upsert_sql(False)}


def _process_single_project(p: dict, h_id: str) -> dict:
    """Функція для паралельного виконання (Worker Task). Збирає деталі 1 проекту."""
    p_url = normalize_url(p.get("project_url", "")) or ""
    # Ключ обчислюється від НОРМАЛІЗОВАНОГО URL (етап 21): інакше той самий
    # проєкт у двох написаннях дав би два id. `fallback` (назва + хакатон)
    # лишається для проєктів без посилання, як і раніше.
    p_id = entity_id(p_url, fallback=p.get("title", "") + h_id)

    pdetail = scrape_project_detail(p_url) if p_url else {}
    # `{}` = збій мережі/парсингу. НЕ те саме, що «сторінка завантажилась,
    # але поле порожнє»: у першому випадку ми НІЧОГО не знаємо про збагачення.
    detail_ok = bool(pdetail)

    github_url = pdetail.get("github_url", "")
    github = get_github_metrics(github_url) if github_url else {}

    tech_tags = pdetail.get("tech_tags") or p.get("tech_tags", [])
    is_winner = p.get("is_winner", False) or (pdetail.get("prize_track") is not None)

    return {
        "id": p_id,
        "title": p.get("title", ""),
        "description": p.get("description", ""),
        "tech_tags": tech_tags,
        "team_size": pdetail.get("team_size", 1),
        "likes": p.get("likes", 0),
        "github_url": github_url,
        "demo_url": pdetail.get("demo_url"),
        "is_winner": is_winner,
        "prize_track": pdetail.get("prize_track"),
        "readme_length": github.get("readme_length", 0),
        "commit_count": github.get("commit_count_48h", 0),
        "url": p_url,
        "detail_ok": detail_ok,
    }

def run_full_ingestion(max_pages: int = 50, hackathons: list[dict] | None = None):
    """
    Повний цикл збору даних з Devpost.
    Використовує Lightweight ThreadPool для паралельного I/O мережі,
    уникаючи важких Celery/Redis.

    `hackathons` — готовий список записів замість API-списку. Потрібен для
    ТОЧКОВОГО ретро-скрапінгу (етап 23): API-список віддає лише свіжі
    завершені хакатони, а наші старі записи з нього випали (виміряно:
    10 із 87 після 60 сторінок). Записи формуються з нашої БД
    (`scripts/retro_scrape.py`).
    """
    logger.info("Запуск ініціалізації бази даних...")
    init_db()

    if hackathons is not None:
        hackathons_list = hackathons
        logger.info(f"Отримано готовий список із {len(hackathons_list)} хакатонів.")
    else:
        hackathons_list = fetch_ended_hackathons(max_pages=max_pages)
        logger.info(f"Отримано список із {len(hackathons_list)} хакатонів. Починаємо оркестрацію...")
    
    for idx, h in enumerate(hackathons_list, start=1):
        # Нормалізація ПЕРЕД ключем (етап 21 PLAN_64): інакше http/https,
        # завершальний слеш або utm_* дали б інший uuid5 → замість оновлення
        # дублікат.
        h_url = normalize_url(h.get("url", ""))
        h_title = h.get("title", "")

        if not h_url:
            continue

        if any(word in h_title.lower() for word in STOP_WORDS):
            logger.info(f"[{idx}/{len(hackathons_list)}] 🚫 Відфільтровано: {h_title}")
            continue

        h_id = entity_id(h_url)

        # Раніше тут був пропуск `if exists: continue` — «повторний скрейп
        # блокувався»: другий прогін нічого не оновлював, а `scraped_at`
        # залишався старим. Тепер `ON CONFLICT (id) DO UPDATE` робить запис
        # ідемпотентним: однакова кількість рядків + свіжіші дані.
        logger.info(f"[{idx}/{len(hackathons_list)}] Збір даних: {h_title}...")
        
        try:
            detail = scrape_hackathon_detail(h_url)
            # Пропускаємо ЛИШЕ за відсутності відповіді (scrape повернув `{}`).
            # Раніше тут було `if not sponsors: continue`, що також відкидало
            # сторінки, які завантажились, але не мають логотипів спонсорів, —
            # і такий хакатон НІКОЛИ не оновився б. Етап 23 (ретро-скрапинг)
            # потребує, щоб оновлювався кожен реально доступний хакатон.
            if not detail:
                logger.warning(f"⚠️ Детальну сторінку не завантажено, пропущено: {h_title}")
                continue

            sponsors = detail.get("sponsors", [])
            
            subdomain = extract_subdomain(h_url)
            projects = fetch_hackathon_projects(subdomain)
            logger.info(f"Знайдено проектів для обробки: {len(projects)}")
            # --- СТРИМІНГОВИЙ ЗАПИС ТА ПАРАЛЕЛЬНА ОБРОБКА БАТЧАМИ ---
            # Дати парсимо по-людськи (етапи 12/18 PLAN_64): раніше тут був
            # зріз рядка [:10]/[-10:] і в базу потрапляло сміття 'Apr 05 - 0'
            # (F6), що отруювало ознаку days_before_deadline. `date_parse_ok`
            # фіксує якість парсингу: False = рядок був, але ми його не
            # зрозуміли (див. docs/DATA_CONTRACT.md, розділ hackathons).
            period = parse_submission_period_detailed(h.get("submission_period_dates"))

            # ФОЛБЕК НА JSON-LD (етап 23): API-список більше не віддає наших
            # старих хакатонів — виміряно 2026-12-01, після 60 сторінок
            # (1200 записів) знайдено лише 10 із 87. Без цього фолбеку
            # перескрап не оновив би дати для 77 рядків. Сторінка хакатону
            # має schema.org `startDate`/`endDate` — на КОЖНІЙ (20/20);
            # `scrape_hackathon_detail` уже витягує їх у `start_date`/`end_date`.
            # Беремо його лише коли список не дав ISO-дати.
            if period["start"] is None and detail.get("start_date"):
                period = {
                    "start": detail["start_date"],
                    "end": detail.get("end_date"),
                    "ok": True,
                }

            start_date, end_date, date_parse_ok = period["start"], period["end"], period["ok"]
            if not date_parse_ok:
                logger.warning(
                    f"⚠️ Не вдалося розібрати дати хакатону {h_title!r}: "
                    f"{h.get('submission_period_dates')!r} -> NULL"
                )
            con = get_connection()
            try:
                con.execute("BEGIN")
                # Ідемпотентний запис (етап 21): `id` = uuid5(нормалізований url),
                # тож повторний прогін потрапляє в цей самий конфлікт і ОНОВЛЮЄ
                # рядок, а не дублює й не блокує. `id` не змінюється,
                # `scraped_at` — оновлюється.
                #
                # Збагачення з детальної сторінки тут можна оновлювати
                # безумовно: вище стоїть `if not detail: continue`, тобто до
                # цього INSERT ми потрапляємо лише з реально завантаженою
                # сторінкою (деталі й спонсори — з неї самої).
                con.execute("""
                    INSERT INTO hackathons (
                        id, url, title, organizer, start_date, end_date, date_parse_ok,
                        prize_total, prize_amount, prize_currency, participant_count,
                        themes, sponsors, judging_criteria, scraped_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, current_timestamp)
                    ON CONFLICT (id) DO UPDATE SET
                        url = excluded.url,
                        title = excluded.title,
                        organizer = excluded.organizer,
                        start_date = excluded.start_date,
                        end_date = excluded.end_date,
                        date_parse_ok = excluded.date_parse_ok,
                        prize_total = excluded.prize_total,
                        prize_amount = excluded.prize_amount,
                        prize_currency = excluded.prize_currency,
                        participant_count = excluded.participant_count,
                        themes = excluded.themes,
                        sponsors = excluded.sponsors,
                        judging_criteria = excluded.judging_criteria,
                        scraped_at = now()
                """, [
                    h_id, h_url, h_title, h.get("organization_name"),
                    start_date, end_date, date_parse_ok,
                    detail.get("prize_total"), detail.get("prize_amount"),
                    detail.get("prize_currency"),
                    # 0 більше НЕ використовуємо як «немає даних» — це NULL
                    detail.get("participant_count"),
                    json.dumps(detail.get("themes", [])), json.dumps(sponsors),
                    detail.get("judging_criteria", "")
                ])
                
                # from itertools import islice
                batch_size = 50
                project_iter = iter(projects)
                
                # max_workers=2 для AMD A4 (Lightweight Distributed Processing)
                with ThreadPoolExecutor(max_workers=2) as executor:
                    while True:
                        batch = list(islice(project_iter, batch_size))
                        if not batch:
                            break
                            
                        futures = [executor.submit(_process_single_project, p, h_id) for p in batch]
                        for future in as_completed(futures):
                            try:
                                pd = future.result()
                                # Ідемпотентний запис (етап 21): `INSERT OR IGNORE`
                                # мовчки кидав повторний проєкт і НЕ оновлював
                                # `scraped_at`; тепер `ON CONFLICT (id) DO UPDATE`
                                # оновлює. Якщо сторінку деталей не вдалося
                                # завантажити (`detail_ok=False`), збагачення
                                # НЕ чіпається — збій мережі не змиває відомі
                                # дані на порожні (правило «невідомо ≠ нуль»).
                                con.execute(
                                    _PROJECT_UPSERT[pd["detail_ok"]],
                                    [
                                        pd["id"], h_id, pd["title"], pd["description"],
                                        json.dumps(pd["tech_tags"]), pd["team_size"], pd["likes"],
                                        pd["github_url"], pd["demo_url"], pd["is_winner"],
                                        pd["prize_track"],
                                        # Мітка обчислюється в момент запису (етап 20):
                                        # бейдж треку != перемога. Правило — award_classifier.
                                        classify_award(pd["prize_track"], pd["is_winner"]),
                                        None, pd["readme_length"],
                                        pd["commit_count"], pd["url"]
                                    ]
                                )
                            except Exception as e:
                                logger.error(f"Помилка в worker thread або записі БД: {e}")
                                
                con.commit()
                logger.info(f"✅ Збережено в БД: {h_title} ({len(projects)} проектів)")
            except Exception as e:
                try:
                    con.execute("ROLLBACK")
                except Exception:
                    pass
                logger.error(f"Помилка запису в БД: {e}")
            finally:
                con.close()
                
        except Exception as e:
            logger.error(f"Помилка збору хакатону: {e}")
            
        time.sleep(2)
        
    logger.info("Оркестрацію успішно завершено.")

if __name__ == "__main__":
    run_full_ingestion(max_pages=50)
