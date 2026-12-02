"""Fix 4: the database is loaded once, from a local file, and shared."""
from sqlalchemy import text

from utils.utils import CHINOOK_SQL, get_engine_for_chinook_db


def test_database_file_is_in_the_repo():
    assert CHINOOK_SQL.exists(), "data/Chinook_Sqlite.sql should be committed"


def test_engine_is_created_once_and_shared():
    assert get_engine_for_chinook_db() is get_engine_for_chinook_db()


def test_database_has_expected_data():
    with get_engine_for_chinook_db().connect() as conn:
        customers = conn.execute(text("SELECT COUNT(*) FROM Customer")).scalar()
        invoices = conn.execute(text("SELECT COUNT(*) FROM Invoice")).scalar()
    assert customers == 59
    assert invoices == 412
