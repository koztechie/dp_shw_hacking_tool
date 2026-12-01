import pandas as pd
from unittest.mock import patch, MagicMock
from src.ml.feature_store import LightweightFeatureStore

class TestFeatureStore:
    """Тести для Feature Store ( snapshot, data quality monitoring, training data retrieval)."""

    @patch("src.ml.feature_store.duckdb.connect")
    @patch("src.ml.feature_store.STORE_DIR")
    def test_snapshot_features_success(self, mock_store_dir, mock_connect):
        mock_con = MagicMock()
        mock_connect.return_value = mock_con
        mock_store_dir.__truediv__.return_value = MagicMock()
        
        fs = LightweightFeatureStore()
        path = fs.snapshot_features()
        
        assert path != ""
        mock_con.execute.assert_called_once()
        mock_con.close.assert_called_once()

    @patch("src.ml.feature_store.duckdb.connect")
    def test_snapshot_features_error(self, mock_connect):
        mock_connect.side_effect = Exception("Copy failed")
        
        fs = LightweightFeatureStore()
        path = fs.snapshot_features()
        
        assert path == ""

    @patch("src.ml.feature_store.duckdb.connect")
    @patch("src.ml.feature_store.sentry_sdk")
    def test_get_training_data_and_monitoring(self, mock_sentry, mock_connect):
        mock_con = MagicMock()
        
        # Створюємо синтетичні дані, які тригерять усі Quality Alerts
        df = pd.DataFrame({
            "uses_sponsor_tech": [0.0] * 10,
            "tech_count": [1] * 10,
            "has_social_angle": [0] * 10,
            "description_length": [100] * 10,
            "has_github": [0.0] * 10, # mean < 0.05
            "readme_length": [0] * 10,
            "commit_count_48h": [0] * 10,
            "novelty_score": [0.5] * 10,
            "sponsor_challenge_match": [0] * 10,
            "has_video_demo": [0] * 10,
            "competition_density": [1.0] * 10,
            "prize_numeric": [100] * 10,
            "semantic_pca_1": [0.1] * 10, # var = 0
            "semantic_pca_2": [0.2] * 10,
            "semantic_pca_3": [0.3] * 10,
            "github_stars": [0] * 10,
            "likes": [5] * 10,
            "team_size": [2] * 10,
            "is_winner": [0] * 10
        })
        mock_con.execute.return_value.fetch_arrow_table.return_value.to_pandas.return_value = df
        mock_connect.return_value = mock_con
        
        fs = LightweightFeatureStore()
        result_df = fs.get_training_data()

        assert len(result_df) == 10
        assert mock_sentry.capture_message.call_count == 3
        mock_con.close.assert_called_once()


class TestFeatureSelectionSSSOT:
    """Етап 12 PLAN_64: набір ознак має бути ОДНИМ у config.features і в SQL.

    Захист від «попливших» ознак: якщо хтось додасть/прибере колонку в одному
    місці і забуде інше, навчання і інференс розійдуться — а це тиха втрата
    точності, яку жоден тест продуктивності не покаже.
    """

    @patch("src.ml.feature_store.duckdb.connect")
    def test_training_query_uses_sssot_columns_in_order(self, mock_connect):
        mock_con = MagicMock()
        mock_con.execute.return_value.fetch_arrow_table.return_value.to_pandas.return_value = (
            pd.DataFrame()
        )
        mock_connect.return_value = mock_con

        with patch.object(LightweightFeatureStore, "_monitor_data_quality"):
            LightweightFeatureStore().get_training_data()

        sql = mock_con.execute.call_args[0][0]
        from config.features import DB_FEATURE_COLUMNS, PROJECT_FEATURE_COLUMNS

        expected = ", ".join(
            [f"f.{c}" for c in DB_FEATURE_COLUMNS] + [f"p.{c}" for c in PROJECT_FEATURE_COLUMNS]
        )
        assert expected in sql, "SELECT не збігається з config/features.py"
        assert "p.is_winner" in sql and "p.scraped_at" in sql
        # Цільова змінна не має потрапити в набір ознак
        assert "f.is_winner" not in sql

    def test_config_feature_sets_are_consistent(self):
        from config.features import (
            DB_FEATURE_COLUMNS,
            FEATURE_TARGET,
            ML_FEATURES,
            PROJECT_FEATURE_COLUMNS,
        )

        assert list(ML_FEATURES) == list(DB_FEATURE_COLUMNS) + list(PROJECT_FEATURE_COLUMNS)
        assert FEATURE_TARGET not in ML_FEATURES
        # Типи мають бути простими (bool/int/float), бо з ними працює sklearn
        assert all(t in (bool, int, float) for t in ML_FEATURES.values())
        # Ключові ознаки точності присутні
        for critical in ("novelty_score", "semantic_pca_1", "competition_density", "prize_numeric"):
            assert critical in ML_FEATURES

    def test_validate_columns_reports_missing(self):
        from config.features import ML_FEATURES, validate_columns

        assert validate_columns(list(ML_FEATURES)) == []
        assert validate_columns(["nope_1", "nope_2"]) == ["nope_1", "nope_2"]
