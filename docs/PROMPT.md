Виконай це завдання:
```
#### Етап 3. Відновлення середовища: uv + Python 3.12
- **Кроки:** ① `pipx install uv` (або офіційний інсталятор); ② `uv python install 3.12`; ③ `uv venv --python 3.12 venv`; ④ додати до `requirements.txt` `sentence-transformers` (жорсткий import у `embedder.py`) і `shap` як опціональний; **прибрати `google-genai`** (ніде не імпортується); ⑤ `uv pip install --python venv/bin/python -r requirements.txt`; ⑥ `uv pip freeze > requirements.lock.txt`.
- **Приймання:** `venv/bin/python -V` → 3.12.x; проходять `import duckdb, fastapi, sklearn, xgboost, sentence_transformers, pytest`; `import duckdb; duckdb.sql('select 42')` без SIGILL (перевірка F4).
- **Антикрихкість:** стресор «залежності згнили/нема колес» → гард `requirements.lock.txt` + скрипт `scripts/check_env.sh` (імпорти + версії); відкат = перестворити venv з lock-файлу.
- **Час:** 45–90 хв (мережа).
```

Після виконання познач це завдання як завершене у файлі `/home/koztechie/projects/dp-shw-hacking-tool/docs/PLAN_64.md`.

Якщо ти не можеш виконати це завдання самостійно, підготуй актуальну й антикрихку максимально детальну практичну покрокову інструкцію для його реалізації.
