from pathlib import Path

import pandas as pd
from unittest.mock import patch, MagicMock
from src.ml.feature_store import LightweightFeatureStore

class TestFeatureStore:
    """Тести для Feature Store ( snapshot, data quality monitoring, training data retrieval)."""

    @patch("src.ml.feature_store.duckdb.connect")
    @patch("src.ml.feature_store.STORE_DIR")
    def test_snapshot_features_success(self, mock_store_dir, mock_connect):
        """Етап 29: два виклики `execute` — читання для хешу і запис COPY."""
        mock_con = MagicMock()
        mock_connect.return_value = mock_con
        # Без явного DataFrame мок повертав би MagicMock, чий `empty` —
        # truthy, і `snapshot_features` вирішив би «датасет порожній».
        mock_con.execute.return_value.fetchdf.return_value = pd.DataFrame(
            {"project_id": ["p1"], "is_winner": [True]}
        )
        # І та сама пастка для `exists()`: MagicMock теж truthy => «файл уже
        # є» => код повернувся б рано, ніколи не виконавши COPY.
        mock_store_dir.__truediv__.return_value.exists.return_value = False

        fs = LightweightFeatureStore()
        path = fs.snapshot_features()

        assert path != ""
        # 1) SELECT для обчислення хеша, 2) COPY для запису
        assert mock_con.execute.call_count == 2
        assert "COPY" in mock_con.execute.call_args[0][0]
        mock_con.close.assert_called_once()

    @patch("src.ml.feature_store.duckdb.connect")
    def test_snapshot_features_error(self, mock_connect):
        mock_connect.side_effect = Exception("Copy failed")

        fs = LightweightFeatureStore()
        path = fs.snapshot_features()

        assert path == ""

    @patch("src.ml.feature_store.duckdb.connect")
    @patch("src.ml.feature_store.STORE_DIR")
    def test_snapshot_features_skips_empty_dataset(self, mock_store_dir, mock_connect):
        """Порожній датасет -> не створюємо порожній паркет (етап 29)."""
        mock_con = MagicMock()
        mock_connect.return_value = mock_con
        mock_store_dir.__truediv__.return_value = MagicMock()
        mock_con.execute.return_value.fetchdf.return_value = pd.DataFrame()

        path = LightweightFeatureStore().snapshot_features()

        assert path == ""
        # Лише читання для хешу; COPY не виконується
        assert mock_con.execute.call_count == 1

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
        mock_con.execute.return_value.fetchdf.return_value = df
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
        # Реальний шлях — `fetchdf()` (див. докстрінг у feature_store):
        # `pyarrow` немає в залежностях, і `fetch_arrow_table` падав би.
        mock_con.execute.return_value.fetchdf.return_value = pd.DataFrame()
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

    def test_prehoc_subset_of_all(self):
        """Приймання етапа 30: `PREHOC ⊆ ALL` + повнота матриці.

        Матриця доступності знімає «витік ознак між тренуванням і
        інференсом» — головний клас дефектів цього проєкту. Якщо набори
        розійдуться (наприклад, post-hoc ознака тихо потрапить у PREHOC),
        scorer почне підставляти для нової ідеї те, чого ще не існує.
        """
        from config.features import (
            ALL_FEATURES,
            COMPUTED_BUT_UNUSED,
            ML_FEATURES,
            POSTHOC_FEATURES,
            PREHOC_FEATURES,
        )

        # Головне приймання
        assert set(PREHOC_FEATURES) <= set(ALL_FEATURES), "PREHOC ⊄ ALL"

        # Повнота: кожна ознака моделі — РІВНО одна з двох
        assert not (set(PREHOC_FEATURES) & set(POSTHOC_FEATURES)), (
            "ознака не може бути й pre-hoc, і post-hoc"
        )
        assert set(PREHOC_FEATURES) | set(POSTHOC_FEATURES) == set(ML_FEATURES), (
            "pre-hoc + post-hoc мають покривати ML_FEATURES рівно"
        )

        # ALL = усе обчислене (модель + невибрані з етапа 29)
        assert set(ML_FEATURES) <= set(ALL_FEATURES)
        assert len(ALL_FEATURES) == len(ML_FEATURES) + len(COMPUTED_BUT_UNUSED)

        # Порядок ML_FEATURES зберігається (важливо для навчання)
        assert list(ALL_FEATURES)[: len(ML_FEATURES)] == list(ML_FEATURES)

        # Жодна ознака не може бути мертвою і водночас активною
        assert not (set(PREHOC_FEATURES) & set(COMPUTED_BUT_UNUSED)), (
            "невибрана ознака не може бути в PREHOC"
        )

    def test_prehoc_is_the_sixteen_the_scorer_needs(self):
        """Pre-hoc — рівно ті 12, що scorer вміє обчислити для нової ідеї."""
        from config.features import POSTHOC_FEATURES, PREHOC_FEATURES

        # Ключі, які НЕ можна знати до хакатону — мають бути post-hoc
        for posthoc in ("has_github", "readme_length", "commit_count_48h",
                        "github_stars", "likes", "has_video_demo"):
            assert posthoc in POSTHOC_FEATURES, f"{posthoc} має бути post-hoc"
            assert posthoc not in PREHOC_FEATURES, f"{posthoc} не може бути pre-hoc"

        # Ключі, які МОЖНА знати до хакатону
        for prehoc in ("description_length", "tech_count", "prize_numeric",
                       "competition_density", "sponsor_challenge_match"):
            assert prehoc in PREHOC_FEATURES

    def test_validate_columns_reports_missing(self):
        from config.features import ML_FEATURES, validate_columns

        assert validate_columns(list(ML_FEATURES)) == []
        assert validate_columns(["nope_1", "nope_2"]) == ["nope_1", "nope_2"]


def test_get_training_data_on_real_db_without_pyarrow(tmp_path):
    """Реальний (НЕ мокований) шлях завантаження навчальних даних.

    Зловлений баг етапа 25: `get_training_data()` викликав
    `fetch_arrow_table()`, а `pyarrow` НЕМАЄ в жодному файлі залежностей —
    отже функція падала з `ModuleNotFoundError` при **кожному** виклику, тобто
    головний шлях завантаження даних для навчання був неробочим.

    Моки це ХОВАЛИ: попередні тести підміняли `fetch_arrow_table`, тому
    зелений прогін нічого не говорив про реальний стан. Тут — справжній
    DuckDB-файл, справжній SQL, жодного підмінювання шляху читання.
    """
    import duckdb

    from src.db import MIGRATIONS

    db = tmp_path / "fs.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)")
    for migration in MIGRATIONS:
        con.execute(migration)
    con.execute(
        """INSERT INTO projects (id, hackathon_id, title, description, is_winner,
                                project_url, award_type)
           VALUES ('p1', 'h1', 'T', 'Достатньо довгий опис проєкту', TRUE,
                   'https://devpost.com/software/x', 'track')"""
    )
    con.execute(
        """INSERT INTO features (project_id, uses_sponsor_tech, tech_count,
                                has_social_angle, description_length, novelty_score,
                                has_github, readme_length, commit_count_48h,
                                sponsor_challenge_match, has_video_demo,
                                competition_density, prize_numeric,
                                semantic_pca_1, semantic_pca_2, semantic_pca_3,
                                github_stars, github_metrics_available)
           VALUES ('p1', TRUE, 5, FALSE, 30, 0.5, TRUE, NULL, NULL,
                   FALSE, FALSE, 1.0, 1000, 0.1, 0.2, 0.3, NULL, FALSE)"""
    )
    con.close()

    from src.ml.feature_store import LightweightFeatureStore

    store = LightweightFeatureStore()
    store.db_path = db          # екземплярний атрибут — підміняємо свідомо
    df = store.get_training_data()

    assert len(df) == 1, f"очікувався 1 рядок, отримано {len(df)}"
    assert "is_winner" in df.columns
    assert list(df["is_winner"]) == [True]
    # NULL-семантика етапа 24 має дійти до DataFrame як NaN, а не як 0.
    # `x != x` тут НЕ працює: pandas повертає `NA`, а не `True`, і порівняння
    # кидає `TypeError: boolean value of NA is ambiguous` — тому `pd.isna`.
    import pandas as pd

    assert pd.isna(df.loc[0, "readme_length"]), (
        "readme_length має бути NaN (не знято), а не перетворений на 0"
    )
    assert pd.isna(df.loc[0, "github_stars"])


# ── Етап 29: паркети оновлюються ЛИШЕ при зміні даних ───────────────────


class TestSnapshotHashing:
    """Хеш вмісту замість копії щоуту за часовою міткою.

    До етапа 29 кожен виклик `snapshot_features()` створював НОВИЙ файл
    `features_v_YYYYmmdd_HHMMSS.parquet` — 11 викликів на тих самих даних
    дали 11 ідентичних файлів по 179 КБ (виміряно). Тепер назва містить
    хеш вмісту: ті самі дані -> той самий файл.

    Тести працюють зі СПРАВЖНІМ DuckDB і СПРАВЖНІМ записом на диск — моки
    тут би нічого не перевірили (бо саме і в тому, що файл НЕ створюється
    вдруге).
    """

    @staticmethod
    def _make_db(path, prize=1000):
        import duckdb

        from src.db import MIGRATIONS

        con = duckdb.connect(str(path))
        con.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)")
        for m in MIGRATIONS:
            con.execute(m)
        con.execute(
            """INSERT INTO hackathons (id, title, url, prize_total)
               VALUES ('h1', 'H', 'https://devpost.com/software/x', ?)""", [str(prize)]
        )
        con.execute(
            """INSERT INTO projects (id, hackathon_id, title, description,
                                     is_winner, award_type)
               VALUES ('p1', 'h1', 'T', 'Достатньо довгий опис', TRUE, 'track')"""
        )
        con.execute(
            """INSERT INTO features (project_id, uses_sponsor_tech, tech_count,
                                     has_social_angle, description_length, novelty_score,
                                     has_github, sponsor_challenge_match, has_video_demo,
                                     competition_density, prize_numeric,
                                     semantic_pca_1, semantic_pca_2, semantic_pca_3,
                                     github_metrics_available)
               VALUES ('p1', TRUE, 5, FALSE, 30, 0.5, TRUE, FALSE, FALSE,
                       1.0, ?, 0.1, 0.2, 0.3, FALSE)""", [prize]
        )
        con.close()

    def _store(self, tmp_path, store_dir, prize=1000):
        db = tmp_path / "snap.duckdb"
        self._make_db(db, prize=prize)
        store = LightweightFeatureStore()
        store.db_path = db
        return store

    def test_same_data_creates_single_snapshot(self, tmp_path, monkeypatch):
        """Два виклики на тих самих даних -> один файл, без дублікатів."""
        import src.ml.feature_store as fs_mod

        store_dir = tmp_path / "store"
        store_dir.mkdir()
        monkeypatch.setattr(fs_mod, "STORE_DIR", store_dir)

        store = self._store(tmp_path, store_dir)
        first = store.snapshot_features()
        n_after_first = len(list(store_dir.iterdir()))
        second = store.snapshot_features()

        assert first and second
        assert first == second, "ті самі дані мають давати той самий шлях"
        assert n_after_first == 1
        assert len(list(store_dir.iterdir())) == 1, (
            "другий виклик не має створювати дублікат"
        )

    def test_changed_data_creates_new_version(self, tmp_path, monkeypatch):
        """Зміна даних -> НОВА версія (історія версій зберігається)."""
        import src.ml.feature_store as fs_mod

        store_dir = tmp_path / "store"
        store_dir.mkdir()
        monkeypatch.setattr(fs_mod, "STORE_DIR", store_dir)

        store = self._store(tmp_path, store_dir, prize=1000)
        first = store.snapshot_features()

        # Змінюємо ЗНАЧЕННЯ (не кількість рядків і не scraped_at) — саме це
        # ловить хеш вмісту, на відміну від статистики count/max(scraped_at).
        import duckdb

        con = duckdb.connect(str(store.db_path))
        con.execute("UPDATE features SET prize_numeric = 9999 WHERE project_id = 'p1'")
        con.close()

        second = store.snapshot_features()

        assert first != second, "змінені дані мають дати інший шлях"
        assert len(list(store_dir.iterdir())) == 2, (
            "історія версій: обидва файли мають зберегтись"
        )

    def test_hash_is_content_based_not_metadata(self, tmp_path, monkeypatch):
        """Хеш змінюється від ЗМІСТУ, а не від часу виклику."""
        import src.ml.feature_store as fs_mod

        store_dir = tmp_path / "store"
        store_dir.mkdir()
        monkeypatch.setattr(fs_mod, "STORE_DIR", store_dir)

        # Різні дані, але САМИЙ час (фіксуємо: ім'я файла не містить часу)
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        a = self._store(tmp_path / "a", store_dir, prize=1000).snapshot_features()
        b = self._store(tmp_path / "b", store_dir, prize=2000).snapshot_features()

        assert a != b
        assert "features_h_" in Path(a).name
        # Жодного timestamp у назві — інакше «копія щоуту» повернулась би
        assert not any(ch.isdigit() and len(ch) == 14 for ch in Path(a).name.split("_"))

    def test_content_hash_distinguishes_single_cell_change(self):
        """Навіть ЗМІНА ОДНІЄЇ КЛІТИНКИ дає інший хеш (не count/scraped_at)."""
        df1 = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        df2 = pd.DataFrame({"a": [1, 2], "b": ["x", "z"]})  # одна клітинка

        assert LightweightFeatureStore._content_hash(df1) != LightweightFeatureStore._content_hash(df2)
        # а ті самі дані -> той самий хеш (детермінованість)
        assert LightweightFeatureStore._content_hash(df1) == LightweightFeatureStore._content_hash(
            pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        )
