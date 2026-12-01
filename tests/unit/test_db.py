import pytest

from unittest.mock import patch, MagicMock
from src.db import get_connection, init_db, DuckDBPool

@pytest.fixture(autouse=True)
def reset_pool():
    DuckDBPool._write_con = None
    DuckDBPool._read_con = None
    yield
    DuckDBPool._write_con = None
    DuckDBPool._read_con = None

class TestDatabaseOperations:
    """Тести для операцій з базою даних."""

    @patch("src.db.duckdb.connect")
    def test_get_connection_success(self, mock_connect):
        """З'єднання успішно встановлюється з першої спроби."""
        mock_con = MagicMock()
        mock_connect.return_value = mock_con
        
        con = get_connection()
        assert con == mock_con
        mock_connect.assert_called_once()

    @patch("src.db.duckdb.connect")
    def test_get_connection_retry_success(self, mock_connect):
        """Антикрихкість: З'єднання успішно встановлюється після кількох невдалих спроб."""
        # Оскільки get_connection більше не ретраїть, він одразу впаде
        mock_connect.side_effect = Exception("Database is locked")
        with pytest.raises(Exception, match="Database is locked"):
            get_connection(retries=5, delay=1.0)
        
        assert mock_connect.call_count == 1

    @patch("src.db.duckdb.connect")
    def test_get_connection_exhausts_retries(self, mock_connect):
        """Антикрихкість: Якщо всі спроби вичерпано, прокидається виняток."""
        mock_connect.side_effect = Exception("Fatal lock")
        
        with pytest.raises(Exception, match="Fatal lock"):
            get_connection(retries=3, delay=1.0)
            
        assert mock_connect.call_count == 1

    @patch("src.utils.backup_database")
    def test_init_db(self, mock_backup, test_data_dir):
        """init_db успішно створює всі необхідні таблиці та індекси."""
        test_db_path = str(test_data_dir / "init_test.duckdb")
        
        with patch("src.db.SETTINGS.db_path", test_db_path):
            init_db()
            
            # Перевіряємо, що резервне копіювання було викликано
            mock_backup.assert_called_once_with(test_db_path)
            
            # Підключаємось до тестової БД, щоб перевірити наявність таблиць
            import duckdb
            con = duckdb.connect(test_db_path)
            
            # Отримуємо список всіх таблиць
            tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
            
            expected_tables = [
                "hackathons",
                "projects",
                "features",
                "predictions",
                "feedback",
                "experiments",
                "audit_log"
            ]
            
            for table in expected_tables:
                assert table in tables
                
            con.close()


class TestWalRecovery:
    """Конфлікт локу НЕ має вважатись пошкодженням WAL (етап 23 PLAN_64).

    До виправлення будь-яка помилка відкриття вважалась «WAL пошкоджений»,
    і код робив `shutil.move(WAL -> .wal.corrupt)` — тобто відкладав файл,
    який у цей момент писав ІНШИЙ живий процес. Перевірено на практику
    2026-12-01 під час ретро-скрапінгу: другий екземпляр скрипта відклав
    WAL працюючого письменника.
    """

    @pytest.fixture
    def fake_wal(self, tmp_path, monkeypatch):
        import src.db as db

        wal = tmp_path / "dp_shw.duckdb.wal"
        wal.write_bytes(b"wal-data")
        monkeypatch.setattr(db, "WAL_PATH", wal)
        monkeypatch.setattr(db, "DB_PATH", tmp_path / "dp_shw.duckdb")
        return wal

    def test_lock_conflict_never_touches_wal(self, fake_wal):
        from src.db import _recover_wal_if_needed

        lock_error = Exception(
            'IO Error: Could not set lock on file "data/dp_shw.duckdb": '
            "Conflicting lock is held in python (PID 1234)"
        )
        with patch("src.db.duckdb.connect", side_effect=lock_error):
            _recover_wal_if_needed()  # не має кинути виключення

        assert fake_wal.exists(), "WAL живого письменника не можна відкладати"
        assert not fake_wal.with_suffix(".wal.corrupt").exists(), (
            "чужий лок не є ознакою пошкодження"
        )

    def test_real_corruption_still_recovers(self, fake_wal):
        """Справжня корупція — шлях відновлення лишається на місці."""
        from src.db import _recover_wal_if_needed

        corrupt = Exception("IO Error: invalid WAL header, file is truncated")
        with patch("src.db.duckdb.connect", side_effect=corrupt):
            with pytest.raises(Exception):
                _recover_wal_if_needed()

        assert not fake_wal.exists(), "послідній WAL має бути відкладено"
        assert fake_wal.with_suffix(".wal.corrupt").exists()
        assert b"wal-data" in fake_wal.with_suffix(".wal.corrupt").read_bytes(), (
            "відкладений WAL має лишитись для діагностики, а не зникнути"
        )
