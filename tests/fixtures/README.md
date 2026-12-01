# Golden-фікстури

Заморожена копія **реальної розмітки Devpost** (етап 22 PLAN_64). Це і є
«детектор зміни, а не здогад»: тести парсерів на цих файлах ловлять регресію
**нашого** коду, а `tests/integration/test_live_markup.py` (маркер
`requires_api`) дивиться на живий Devpost і лапає **зміну його розмітки**.

## Що лежить

| Файл | Джерело | Що перевіряє |
|---|---|---|
| `json/hackathon_list_api.json` | `devpost.com/api/hackathons?status=ended` | список завершених (те, що тягне `fetch_ended_hackathons`) |
| `html/hackathon_detail.html` | `urdu-ai-hackathon.devpost.com` | приз **без** суми (`1 non-cash prize`), учасники, теми, спонсори |
| `html/hackathon_detail_rich.html` | `openai.devpost.com` | грошовий приз `$ 100,000`, 46642 учасники, банер |
| `html/hackathon_detail_alt.html` | `code-fest.devpost.com` | інший формат, `students_only=True` |
| `html/project_gallery.html` | `urdu-ai-hackathon…/project-gallery?page=1` | 5 карток, 4 переможці |
| `html/project_gallery_winners.html` | `acshacks.devpost.com/…/project-gallery` | 8 карток, 4 переможці |
| `html/project_gallery_empty.html` | `urdu-ai-hackathon…/page=2` | **порожня** галерея (0 карток) |
| `html/project_page.html` | `devpost.com/software/flashai-studio` | переможець **без** GitHub |
| `html/project_page_winner.html` | `devpost.com/software/nadi-ai-health-context-engine` | GitHub + 2 номінації |
| `html/project_page_empty.html` | `devpost.com/software/sustainable-mobility-solutions` | **порожні** дані: ні GitHub, ні номінацій |

Очікувані значення (дати, ціни, кількості, назви) зафіксовані в
`tests/unit/test_golden_fixtures.py`.

## Нормалізація

1. **усі `<script>`, `<style>` і HTML-коментарі** — там живуть CSRF-токени,
   ідентифікатори й 70% обсягу сторінки (130 КБ → 35 КБ). Жоден наш селектор
   від них не залежить — це перевіряється автоматично (див. нижче);
2. `<meta name="csrf-token">` і поля форми → `REDACTED`;
3. email-адреси → `user@example.com`.

Гард при записі: `scripts/fetch_fixtures.py` спершу рахує **семантичні ознаки**
на сирому і нормалізованому HTML і **відмовляється писати**, якщо вони
різні. Тобто зіпсована фікстура не потрапить у репозиторій мовчки.

## Оновлення

Потрібна мережа; **не частина pytest**:

```bash
venv/bin/python scripts/fetch_fixtures.py
```

Після оновлення запусти обидва прогони — саме вони й відповідають за розділення:

```bash
pytest -m "not requires_api"   # офлайн: гейт (check.sh і CI)
pytest -m requires_api         # живий Devpost: детектор зміни розмітки
```

**Живі лічильники.** Деякі очікувані значення — це числа з живої сторінки
(`participant_count` = 46641 у `hackathon_detail_rich.html`). Після
оновлення фікстури воно може зсунутись на одиниці-дві. Саме тому воно
зазначене **точно**, а не діапазоном: зсув тоді видно в `git diff` тесту —
а це і є сигнал, що сторінка змінилась. Після `fetch_fixtures.py`
прогони зазвичай вимагають оновити 1–2 такі числа.

```bash
pytest -m "not requires_api"   # офлайн: гейт (check.sh і CI)
pytest -m requires_api         # живий Devpost: детектор зміни розмітки
```

Якщо червоний **`-m requires_api`**, а офлайн зелений → Devpost змінив
розмітку. Тоді: онови фікстури скриптом, подивись `git diff tests/fixtures/`
(це і є видима диференція розмітки), поправ селектори в коді — і поки
офлайн-тести не зелені, ретро-скрапінг (етап 23) робити не можна.
