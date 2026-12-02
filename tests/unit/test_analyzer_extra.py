import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

from src.analyzer.assets_generator import generate_project_assets
from src.scraper.realtime_news import get_realtime_sponsor_news
from src.analyzer.techspec_pipeline import generate_and_save_techspec
from src.analyzer.batch_features import run_batch_feature_extraction

class TestAnalyzerExtra:
    """Додаткові тести для генератора ассетів, Real-time новин та пайплайнів ТЗ."""

    @patch("src.analyzer.assets_generator.generate_json_with_failover")
    def test_generate_project_assets_success(self, mock_failover):
        """Успішна генерація ассетів коду та промптів."""
        mock_failover.return_value = {
            "bash_setup_script": "mkdir test",
            "ui_prompts": ["dashboard UI"],
            "video_prompts": ["intro animation"]
        }
        techspec = {"project_name": "Test project"}
        
        result = generate_project_assets(techspec)
        
        assert result["bash_setup_script"] == "mkdir test"
        mock_failover.assert_called_once()

    @patch("src.analyzer.assets_generator.generate_json_with_failover")
    def test_generate_project_assets_fallback(self, mock_failover):
        """Фоллбек при збої AI-генератора ассетів."""
        mock_failover.return_value = {"fallback": True}
        techspec = {"project_name": "Test project"}
        
        result = generate_project_assets(techspec)
        
        assert "fallback" not in result
        assert "bash_setup_script" in result
        assert "dashboard" in result["ui_prompts"][0].lower()

    @patch("src.scraper.realtime_news.safe_get")
    def test_get_realtime_sponsor_news(self, mock_safe_get):
        """Успішне отримання JIT-новин про спонсорів."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "hits": [
                {"title": "OpenAI releases GPT-5"},
                {"title": "GPT-5 API details"}
            ]
        }
        mock_safe_get.return_value = mock_response

        news = get_realtime_sponsor_news(["OpenAI"])
        
        assert "GPT-5" in news
        assert mock_safe_get.call_count == 1

    @patch("src.scraper.realtime_news.safe_get")
    def test_get_realtime_sponsor_news_empty(self, mock_safe_get):
        """Обробка порожнього списку новин."""
        mock_safe_get.return_value = None
        news = get_realtime_sponsor_news(["NonExistentSponsor"])
        assert "No recent breaking news" in news

    @patch("src.analyzer.techspec_pipeline.get_connection")
    @patch("src.analyzer.techspec_pipeline.get_realtime_sponsor_news")
    @patch("src.analyzer.techspec_pipeline.generate_techspec")
    @patch("src.analyzer.techspec_pipeline.get_cached")
    @patch("src.analyzer.techspec_pipeline.set_cache")
    def test_generate_and_save_techspec_no_cache(self, mock_set, mock_get_cached, mock_gen_spec, mock_news, mock_db_conn):
        """Генерація ТЗ з нуля (без кешу) та збереження в БД."""
        mock_get_cached.return_value = None
        mock_news.return_value = "OpenAI updates"
        mock_gen_spec.return_value = {"tech_stack": "FastAPI"}
        
        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = (
            '{"sponsor_tech_used": ["OpenAI"]}', # idea JSON
            '["OpenAI"]' # sponsors list raw
        )
        mock_db_conn.return_value = mock_con

        spec = generate_and_save_techspec("pred-123", 1, "https://hack.com")
        
        assert spec["tech_stack"] == "FastAPI"
        mock_gen_spec.assert_called_once()
        mock_con.commit.assert_called_once()
        mock_con.close.assert_called_once()

    @patch("src.utils.memory_guard.MemoryGuard.check_memory")
    @patch("src.analyzer.batch_features.get_connection")
    @patch("src.analyzer.batch_features.EmbedderSingleton.get_model")
    @patch("src.analyzer.batch_features.extract_features")
    @patch("src.analyzer.batch_features.EmbedderSingleton.cleanup")
    def test_run_batch_feature_extraction(self, mock_cleanup, mock_extract, mock_get_model, mock_db_conn, mock_check_mem):
        """Успішне пакетне вилучення ознак для бази даних."""
        mock_check_mem.return_value = True
        
        # Мок для хакатонів
        mock_con = MagicMock()
        mock_hackathons_df = pd.DataFrame({
            "id": ["h1"],
            "title": ["Hack Neon"],
            "organizer": ["Google"]
        })
        mock_projects_df = pd.DataFrame({
            "id": ["p1"],
            "description": ["Cool project description"],
            "hackathon_id": ["h1"]
        })
        
        mock_con.execute.return_value.fetchdf.side_effect = [
            mock_hackathons_df,
            mock_projects_df
        ]
        mock_db_conn.return_value = mock_con

        # Мок для embedder та extract_features
        mock_embedder = MagicMock()
        mock_embedder.encode.return_value = np.random.normal(0, 1, (4, 384)) # 4 embeds to pass PCA > 3 condition
        mock_get_model.return_value = mock_embedder
        
        # Додамо ще описи, щоб len(descriptions) > 3 пройшов
        mock_projects_df_large = pd.DataFrame({
            "id": ["p1", "p2", "p3", "p4"],
            "description": ["desc1", "desc2", "desc3", "desc4"],
            "hackathon_id": ["h1"] * 4
        })
        mock_con.execute.return_value.fetchdf.side_effect = [
            mock_hackathons_df,
            mock_projects_df_large
        ]

        mock_extract.return_value = {
            "uses_sponsor_tech": 1, "tech_count": 5, "has_social_angle": 0,
            "description_length": 25, "has_github": 1, "readme_length": 100,
            "commit_count_48h": 2, "sponsor_challenge_match": 1,
            "has_video_demo": 1, "competition_density": 0.5, "prize_numeric": 500,
            "github_stars": 10, "repo_size": 2048, "repo_issues": 1,
            "days_before_deadline": 2, "prize_per_team": 250, "organizer_reputation": 5,
            # Етап 24: прапор наявності метрик GitHub
            "github_metrics_available": True
        }

        run_batch_feature_extraction()
        
        mock_get_model.assert_called_once()
        mock_extract.assert_called()
        mock_con.commit.assert_called_once()
        mock_cleanup.assert_called_once()
        mock_con.close.assert_called_once()


def test_features_insert_arity_matches():
    """Гард: кількість колонок `INSERT` має збігатися з плейсхолдерами.

    Зловлений баг етапа 24: при додаванні `github_metrics_available` я додав
    колонку, але забув `?`. Юніт-тест НЕ це зловив, бо `con.execute` замоканий
    MagicMock-ом, який не рахує параметри — і лише справжній прогін (з БД)
    дав `Parameter argument/count mismatch`. Тому перевіряємо текст запиту
    статично, без мережі й без БД.
    """
    import re
    from pathlib import Path

    src = Path("src/analyzer/batch_features.py").read_text(encoding="utf-8")
    match = re.search(
        r"INSERT OR REPLACE INTO features \((.*?)\) VALUES \((.*?)\)",
        src, re.S,
    )
    assert match, "не знайдено INSERT INTO features — структура змінилась"

    columns = [c.strip() for c in match.group(1).replace("\n", " ").split(",") if c.strip()]
    placeholders = match.group(2).count("?")

    assert len(columns) == placeholders, (
        f"{len(columns)} колонок проти {placeholders} плейсхолдерів: "
        f"insert падатиме на реальній БД"
    )
    # І колонки мають існувати в DDL — інакше Binder Error
    from src.db import MIGRATIONS

    ddl = "\n".join(MIGRATIONS)
    assert "CREATE TABLE IF NOT EXISTS features" in ddl
    body = ddl.split("CREATE TABLE IF NOT EXISTS features", 1)[1].split(");", 1)[0]
    ddl_cols = set(re.findall(r"^\s*([a-z_][a-z0-9_]*)\s", body, re.M))
    missing = [c for c in columns if c not in ddl_cols]
    # ALTER-додані колонки не в тілі CREATE — збираємо їх теж
    for m in re.finditer(rf"ALTER TABLE features ADD COLUMN IF NOT EXISTS (\w+)", ddl):
        ddl_cols.add(m.group(1))
    missing = [c for c in columns if c not in ddl_cols]
    assert not missing, f"колонок немає в DDL features: {missing}"


def test_batch_backfill_is_idempotent():
    """Ідемпотентність backfill — ДВА обов'язкові рівні (етап 29 PLAN_64).

    Приймання: «ідемпотентний батч витримує переривання (перезапуск =
    той самий результат)». Це властивість коду, а не одного прогону, тому
    перевіряємо статично (без БД і без ембеддингів):

      1. `INSERT OR REPLACE` — повторна вставка ОНОВЛЮЄ, а не дублює;
      2. `incremental` за замовчуванням True — перезапуск шукає ЛИШЕ
         проєкти без ознак, тобто продовжує з того самого місця.

    Якщо хтось змінить `INSERT OR REPLACE` на `INSERT`, перезапуск почне
    падати на дублікаті PK — а саме це ламає обіцянку «перезапуск =
    той самий результат».
    """
    from pathlib import Path as _Path

    src = _Path("src/analyzer/batch_features.py").read_text(encoding="utf-8")

    assert "INSERT OR REPLACE INTO features" in src, (
        "INSERT OR REPLACE замінено: перезапуск створюватиме дублікати "
        "або падатиме на PRIMARY KEY"
    )
    assert "def run_batch_feature_extraction(incremental: bool = True)" in src, (
        "incremental має бути True за замовчуванням — інакше кожен запуск "
        "перераховуватиме ВСІ хакатони"
    )
    # Шукання саме проєктів без ознак — це і є «продовження з того місця»
    assert "LEFT JOIN features f ON p.id = f.project_id" in src
    assert "WHERE f.project_id IS NULL" in src
    # Кожен хакатон — окремий транзакт: переривання не втрачає ПОВНІСТЮ
    # оброблений хакатон (антикрихкість на рівні батча)
    assert "BEGIN" in src and "ROLLBACK" in src and "con.commit()" in src
