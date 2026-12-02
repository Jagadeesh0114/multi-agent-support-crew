import sqlite3
from functools import lru_cache
from pathlib import Path

import requests
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CHINOOK_SQL = DATA_DIR / "Chinook_Sqlite.sql"
CHINOOK_URL = (
    "https://raw.githubusercontent.com/lerocha/chinook-database/master/"
    "ChinookDatabase/DataSources/Chinook_Sqlite.sql"
)


def show_graph(graph, xray=False):
    """Display a LangGraph mermaid diagram with ASCII fallback."""
    from IPython.display import Image
    try:
        return Image(graph.get_graph(xray=xray).draw_mermaid_png())
    except Exception as e:
        print(f"Image rendering failed: {e}")
        print(graph.get_graph(xray=xray).draw_ascii())
        return None


@lru_cache(maxsize=1)
def get_engine_for_chinook_db():
    """Load the Chinook database ONCE from a local file and share it across all agents.

    Downloads the file only if it is missing.
    """
    if not CHINOOK_SQL.exists():
        DATA_DIR.mkdir(exist_ok=True)
        response = requests.get(CHINOOK_URL, timeout=60)
        response.raise_for_status()
        CHINOOK_SQL.write_bytes(response.content)

    sql_script = CHINOOK_SQL.read_text(encoding="utf-8-sig")
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.executescript(sql_script)
    return create_engine(
        "sqlite://",
        creator=lambda: connection,
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )