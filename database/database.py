"""
SQLite connection helpers (stdlib only — no server, no driver, no setup).
The database file is created automatically at config.DATABASE_PATH.
"""

import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS scan_history (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_type     TEXT    NOT NULL,
    input_summary TEXT    NOT NULL,
    risk_score    REAL    NOT NULL DEFAULT 0,
    verdict       TEXT    NOT NULL,
    details       TEXT,
    created_at    TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_scan_history_scan_type  ON scan_history(scan_type);
CREATE INDEX IF NOT EXISTS ix_scan_history_created_at ON scan_history(created_at);
"""


def _connect() -> sqlite3.Connection:
    config.DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(config.DATABASE_PATH), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")   # safe with several web workers
    conn.execute("PRAGMA busy_timeout=10000")
    return conn


def init_db():
    """Create the table if needed. Safe to call repeatedly."""
    with get_session() as conn:
        conn.executescript(SCHEMA)


@contextmanager
def get_session():
    conn = _connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    print(f"Database ready at: {config.DATABASE_PATH}")
