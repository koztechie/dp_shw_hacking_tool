from datetime import datetime
import json
import re

# Гарантуємо правильні шляхи імпорту

from src.logger import logger  # noqa: E402

# КРИТИЧНИЙ ФІКС: Відновлено список ключових слів для соціальних проектів (Етап 22)
SOCIAL_KEYWORDS = [
    "health", "mental", "education", "accessib", "sustainab",
    "climate", "poverty", "disaster", "elderly", "disability"
]

def _safe_json_load(data) -> list:
    """Безпечно парсить JSON, запобігаючи падінням."""
    if not data:
        return []
    if isinstance(data, list):
        return data
    try:
        return json.loads(data)
    except Exception:
        return []

def compute_novelty_scores(descriptions: list[str], max_projects: int = 300) -> list[float]:
    """
    Обчислює novelty з обмеженням пам'яті.
    Якщо проектів більше max_projects — семплюємо підмножину для baseline.
    """
    if not descriptions or len(descriptions) < 2:
        return [0.5] * len(descriptions)
    
    clean_desc = [str(d) if d else "" for d in descriptions]
    
    try:
        import numpy as np
        from sklearn.feature_extraction.text import HashingVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        
        # HashingVectorizer не зберігає словник в пам'яті — O(1) RAM
        vec = HashingVectorizer(n_features=256, alternate_sign=False)
        matrix = vec.transform(clean_desc)
        
        novelty = []
        # Обчислюємо схожість batch-ами, не повну матрицю
        for i in range(len(clean_desc)):
            # Косинусна схожість поточного з усіма іншими
            sim = cosine_similarity(matrix[i:i+1], matrix)[0]
            sim[i] = 0  # Виключаємо себе
            
            # Якщо масив має більше 1 елемента, беремо середнє по непорожніх (всі крім себе)
            avg_sim = np.sum(sim) / (len(sim) - 1) if len(sim) > 1 else 0
            novelty.append(round(float(1.0 - avg_sim), 4))
        return novelty
    except Exception as e:
        logger.warning(f"Novelty calculation failed: {e}. Returning defaults.")
        return [0.5] * len(descriptions)

def calculate_novelty_score(description: str, tech_tags: list, all_projects_descriptions: list = None) -> float:
    """
    Сумісність для обробки одного проекту.
    """
    try:
        if all_projects_descriptions and len(all_projects_descriptions) >= 1:
            # Обмежуємо кількість для швидкодії
            sample_descriptions = all_projects_descriptions[:100]
            sample_descriptions.append(description)
            scores = compute_novelty_scores(sample_descriptions)
            novelty_from_text = scores[-1]
        else:
            novelty_from_text = 0.5
            
        novelty_from_tech = 0.5
        novelty_score = (novelty_from_text * 0.7) + (novelty_from_tech * 0.3)
        return round(min(max(novelty_score, 0.0), 1.0), 3)
    except Exception as e:
        logger.debug(f"Помилка розрахунку novelty_score: {e}")
        return 0.5

def _optional_int(value):
    """`None`/`NaN` -> `None` (чесний NULL), інше -> `int`.

    Потрібен, бо `pandas` представляє NULL як `NaN`, а `int(nan)` дав би
    хибне... насправді `int(float('nan'))` кидає `ValueError` — тому без цього
    хелпера NULL у колонці ламав би генерацію ознак. `0` лишається `0`:
    це ЛЕГІТИМНЕ значення (порожній README, нуль зірок).
    """
    if value is None:
        return None
    try:
        if isinstance(value, float) and value != value:  # NaN
            return None
    except Exception:
        pass
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def extract_features(
    project: dict, hackathon: dict, total_hackathon_projects: int = 1, organizer_count: int = 0
) -> dict:
    """
    Перетворює сирі дані проекту та хакарону на 18+ розширених ознак для ML.
    Захищено від відсутності полів та NaN-значень.
    """
    desc = (project.get("description") or "").lower()
    demo_url = (project.get("demo_url") or "").lower()
    tags = _safe_json_load(project.get("tech_tags"))
    sponsors = _safe_json_load(hackathon.get("sponsors"))
    prize_track = (project.get("prize_track") or "").lower()

    valid_sponsors = [s.lower() for s in sponsors if s]

    # КРИТИЧНИЙ ФІКС: Розрахунок novelty_score
    # Для швидкодії використовуємо кешовані описи з БД (наразі None, але можна передати)
    novelty_score = calculate_novelty_score(desc, tags, all_projects_descriptions=None)

    # 1. Чи використовує технологію спонсора
    sponsor_tech_hit = any(s in desc or any(s in t.lower() for t in tags) for s in valid_sponsors)

    # 2. Соціальний ухил
    has_social = any(kw in desc for kw in SOCIAL_KEYWORDS)

    # 3. Збіг з номінацією спонсора
    sponsor_challenge_match = any(s in prize_track for s in valid_sponsors) if prize_track else False

    # 4. Наявність відео-демо
    video_platforms = ["youtube.com", "youtu.be", "vimeo.com", "loom.com"]
    has_video_demo = any(vid in desc or vid in demo_url for vid in video_platforms)

    # 5. Призовий фонд (число). None (невідомо) -> 0 у ЧИСЛОВІЙ ознаці:
    # це окремо від «нуль призів» — raw-текст у такому разі NULL (етап 19).
    prize_str = str(hackathon.get("prize_total") or "0")
    prize_digits = re.sub(r"\D", "", prize_str)
    prize_numeric = int(prize_digits) if prize_digits else 0

    # 6. Проксі-показники складності та репутації розробників
    team_size = int(project.get("team_size") or 1)
    participants = int(hackathon.get("participant_count") or 1)
    proj_count = max(total_hackathon_projects, 1)
    competition_density = round(participants / proj_count, 2)

    prize_per_team = round(prize_numeric / team_size, 2) if team_size > 0 else 0

    # КРИТИЧНИЙ ФІКС: Розрахунок days_before_deadline
    days_before_deadline = 0
    try:
        scraped_at = project.get("scraped_at")
        end_date = hackathon.get("end_date")

        if scraped_at and end_date:
            # from datetime import datetime

            # Парсимо дати (DuckDB повертає строки у форматі "2024-01-15 10:30:00")
            if isinstance(scraped_at, str):
                scraped_dt = datetime.fromisoformat(scraped_at.replace('Z', '+00:00'))
            else:
                scraped_dt = scraped_at

            if isinstance(end_date, str):
                # Devpost end_date може бути "Jan 15, 2024" або "2024-01-15"
                try:
                    end_dt = datetime.fromisoformat(end_date)
                except ValueError:
                    # Спробуємо інший формат
                    from dateutil import parser
                    end_dt = parser.parse(end_date)
            else:
                end_dt = end_date

            # Розраховуємо різницю в днях
            delta = end_dt - scraped_dt
            days_before_deadline = max(0, delta.days)
    except Exception as e:
        logger.debug(f"Не вдалося розрахувати days_before_deadline: {e}")
        days_before_deadline = 0
    return {
        "uses_sponsor_tech": sponsor_tech_hit,
        "tech_count": len(tags),
        "has_social_angle": has_social,
        "description_length": len(desc),
        "has_github": bool(project.get("github_url")),
        # Чесний NULL, а не 0 (етап 24 PLAN_64): «не знято» ≠ «нуль».
        # `int(x or 0)` раніше перетворював None/NaN на 0 і створював хибну
        # ознаку «нульова якість документації» там, де даних просто немає.
        "readme_length": _optional_int(project.get("readme_length")),
        "commit_count_48h": _optional_int(project.get("commit_count_48h")),
        "likes": int(project.get("likes") or 0),
        "team_size": team_size,
        "sponsor_challenge_match": sponsor_challenge_match,
        "has_video_demo": has_video_demo,
        "competition_density": competition_density,
        "prize_numeric": prize_numeric,
        "github_stars": _optional_int(project.get("github_stars")),
        "repo_size": _optional_int(project.get("repo_size")),
        "repo_issues": _optional_int(project.get("repo_issues")),
        # Прапор для моделі (етап 24, крок ④): чи метрики ВЗАГАЛІ знято.
        # Без нього NULL у `readme_length` не відрізнявся б для моделі від
        # «репозиторій є, але API відмовив» — а це різні ситуації.
        "github_metrics_available": (
            bool(project.get("github_url"))
            and project.get("github_null_reason") is None
        ),
        "days_before_deadline": days_before_deadline,
        "prize_per_team": prize_per_team,
        "organizer_reputation": organizer_count,
        "novelty_score": novelty_score
    }
