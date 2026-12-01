"""Класифікатор нагород: `grand / track / participation / none` (етап 20 PLAN_64).

Проблема (аудит 148 «переможців»): `is_winner` встановлюється як
`prize_track is not None` (`backfill_db.py`), тобто ЛЮБИЙ бейдж треку робив
проект «переможцем». У 148 «переможців» виявилось, серед іншого,
21 × «Participation Prize», 16 × «Participation & Completion Recognition»,
4 × «Participation Certificates»… Це не перемоги, а відзнаки за участь.
Шум у цільовій змінній — найтихіший вбивця точності моделі.

Правило (зафіксовано в `docs/DATA_CONTRACT.md`, § projects.award_type):

    participation  участь / сертифікат / сваг — НЕ перемога (хибний позитив)
    grand          головний (overall/grand) приз хакатону
    track          перемога в тематичному треку (місце або іменована нагорода)
    none           призів немає: не-переможець, або текст не вдалося
                   зрозуміти (тоді додатково логиться попередження)

Чому `none` для незрозумілого, а не `track`: краще чесний «не знаю»,
ніж вигаданий позитив. Невідоме, що ми не впізнали — це не те саме,
що відома участь, але й не підтверджена перемога.
"""
import re

# ── 1. Відзнака за участь: не є конкурсною перемогою ────────────────────
# Порядок має значення: ці правила застосовуються ПЕРЕД track/grand,
# бо «Participation Prize» містить і «prize», але це не призове місце.
_PARTICIPATION_RE = re.compile(
    r"""
    particip              # Participation / Participation Prize / Participant
                          # («participan» не містить «participat» — тому префікс
                          #  particip, а не participat: інакше 'Participant'
                          #  випадав у none і ставав хибним позитивом)
    | completion          # Participation & Completion Recognition
    | certificate         # Finalist Certificate / Certificate of Highest…
    | swag                # Google Swag Kit / Swag Kit
    | genuine\ effort     # Genuine Effort- All in!
    | honorary\ participation
    | internship
    """,
    re.IGNORECASE | re.VERBOSE,
)

# ── 2. Головний приз хакатону (overall), не трек ───────────────────────
_GRAND_RE = re.compile(
    r"""
    \bgrand\b
    | \boverall\b         # 1st Place Overall / 3rd Overall
    | \bbest\ in\ show\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

# ── 3. Конкурсна перемога: місце або іменована нагорода ─────────────────
# Додатковий сигнал «справжньої» нагороди для міток, що не містять
# слова «place/prize/…» напряму (напр. «Domain Excellence», «People's Choice»).
_TRACK_RE = re.compile(
    r"""
    \bplace\b | \bplaces\b
    | \bprize\b | \bprizes\b
    | \baward\b | \bawards\b
    | \bmention\b
    | \bbest\b
    | \bchampion\b
    | \brunner\b
    | \bfirst\b | \bsecond\b | \bthird\b
    | \b1st\b | \b2nd\b | \b3rd\b
    | \btop\s*\d+\b
    | excellence
    | recognition
    | people'?s          # People's Choice; і опечатка джерела 'People's Coice'
    | \bchoice\b
    | honourable\ mention
    | no-code
    | \bmost\b
    | challenge
    | rankings?
    | \bfinalist\b
    | advanced            # 'Advanced | Mathematics' — рівень/трек нагороди
    """,
    re.IGNORECASE | re.VERBOSE,
)


def classify_award(prize_track, is_winner: bool = False) -> str:
    """Повертає `grand | track | participation | none`.

    Ніколи не вигадує: незрозумілий текст -> `none` + попередження в лозі.
    """
    # Не-переможець або порожнє поле -> none (найпоширеніший випадок: 2371)
    if not is_winner:
        return "none"
    if not prize_track or not isinstance(prize_track, str):
        return "none"

    text = " ".join(prize_track.split())
    if not text:
        return "none"

    # 1) Відзнака за участь — НЕ перемога (спершу, бо містить «prize»)
    if _PARTICIPATION_RE.search(text):
        return "participation"

    # 2) Головний приз хакатону
    if _GRAND_RE.search(text):
        return "grand"

    # 3) Конкурсна перемога в треку
    if _TRACK_RE.search(text):
        return "track"

    # 4) Невідомий текст: чесний none + сигнал для аудиту
    from src.logger import logger

    logger.warning(
        f"⚠️ award_type: текст нагороди не впізнано -> 'none': {prize_track!r}"
    )
    return "none"


# Допустимі значення колонки `projects.award_type`.
AWARD_TYPES = ("grand", "track", "participation", "none")

# Реальні перемоги для задачі «прогноз перемоги»: участь — не перемога.
POSITIVE_AWARD_TYPES = ("grand", "track")


def backfill_award_types(con) -> int:
    """Заповнює `award_type` для рядків, де він NULL. Повертає кількість.

    Викликається з `init_db` (після міграції v5) — тому відновлена з бекапу
    або щойно створена база теж отримує 100% покриття, а не лише та, що
    пройшла через скрапер. Обчислюється ЛИШЕ там, де NULL: на порожній базі
    це no-op, на виробничій — один прохід на 2519 рядків.
    """
    rows = con.execute(
        "SELECT id, prize_track, is_winner FROM projects WHERE award_type IS NULL"
    ).fetchall()
    if not rows:
        return 0
    for project_id, prize_track, is_winner in rows:
        con.execute(
            "UPDATE projects SET award_type = ? WHERE id = ?",
            [classify_award(prize_track, bool(is_winner)), project_id],
        )
    return len(rows)


def audit_awards(con) -> dict:
    """Аудит міток: покриття + відповідність правилу (гард етапу 20 PLAN_64).

    Дві перевірки, обидві потрібні:

    1. **Покриття** — жодного NULL і лише відомі значення. 100% міток.
    2. **Відповідність** — збережений `award_type` збігається з тим, що дає
       правило зараз. Ловить дрейф: коли `prize_track` перезаписали під час
       ретро-скрапінгу, а `award_type` залишився старим.

    Викликається після кожного ретро-скрапінгу (`backfill_db`) — саме той
    гард, що вимагає план: «аудит міток при кожному ретро-скрапінгу».
    """
    total = con.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
    nulls = con.execute(
        "SELECT COUNT(*) FROM projects WHERE award_type IS NULL"
    ).fetchone()[0]
    unknown = con.execute(
        f"""SELECT COUNT(*) FROM projects
            WHERE award_type IS NOT NULL
              AND award_type NOT IN ({",".join("?" * len(AWARD_TYPES))})""",
        list(AWARD_TYPES),
    ).fetchone()[0]

    # Дрейф: збережене значення проти перерахованого за правилом
    rows = con.execute(
        "SELECT id, prize_track, is_winner, award_type FROM projects"
    ).fetchall()
    drift = [
        (project_id, stored, classify_award(track, bool(winner)))
        for project_id, track, winner, stored in rows
        if stored is not None
        and stored != classify_award(track, bool(winner))
    ]

    positive = con.execute(
        f"""SELECT COUNT(*) FROM projects
            WHERE award_type IN ({",".join("?" * len(POSITIVE_AWARD_TYPES))})""",
        list(POSITIVE_AWARD_TYPES),
    ).fetchone()[0]

    result = {
        "total": total,
        "nulls": nulls,
        "unknown_values": unknown,
        "drift": len(drift),
        "drift_samples": drift[:5],
        "positive": positive,
        "ok": nulls == 0 and unknown == 0 and len(drift) == 0,
    }
    return result
