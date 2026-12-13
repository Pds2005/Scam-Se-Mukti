"""
CRUD helpers for the scan_history table (SQLite, stdlib only).
Same function signatures as before, so app.py is unchanged.
"""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from database.database import get_session, init_db
from database.models import row_to_dict, now_iso


def create_scan(scan_type: str, input_summary: str, risk_score: float, verdict: str, details: dict) -> dict:
    with get_session() as conn:
        cur = conn.execute(
            "INSERT INTO scan_history (scan_type, input_summary, risk_score, verdict, details, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (scan_type, (input_summary or "")[:500], float(risk_score), verdict,
             json.dumps(details, default=str), now_iso()),
        )
        row = conn.execute("SELECT * FROM scan_history WHERE id = ?", (cur.lastrowid,)).fetchone()
        return row_to_dict(row)


def get_history(limit: int = 50, offset: int = 0, scan_type: str = None, verdict: str = None) -> list:
    sql, params = "SELECT * FROM scan_history WHERE 1=1", []
    if scan_type:
        sql += " AND scan_type = ?"
        params.append(scan_type)
    if verdict:
        sql += " AND verdict = ?"
        params.append(verdict)
    sql += " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?"
    params += [limit, offset]
    with get_session() as conn:
        return [row_to_dict(r) for r in conn.execute(sql, params).fetchall()]


def get_scan_by_id(scan_id: int):
    with get_session() as conn:
        row = conn.execute("SELECT * FROM scan_history WHERE id = ?", (scan_id,)).fetchone()
        return row_to_dict(row) if row else None


def get_stats(days: int = None) -> dict:
    """Aggregate stats; if `days` is given, only scans from the last N days."""
    where, params = "", []
    if days:
        since = (datetime.now(timezone.utc) - timedelta(days=days)).replace(tzinfo=None)
        where, params = " WHERE created_at >= ?", [since.isoformat(timespec="seconds")]

    with get_session() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM scan_history{where}", params).fetchone()[0] or 0
        by_type = conn.execute(
            f"SELECT scan_type, COUNT(*) FROM scan_history{where} GROUP BY scan_type", params).fetchall()
        by_verdict = conn.execute(
            f"SELECT verdict, COUNT(*) FROM scan_history{where} GROUP BY verdict", params).fetchall()
        avg_risk = conn.execute(
            f"SELECT AVG(risk_score) FROM scan_history{where}", params).fetchone()[0] or 0

    return {
        "total_scans": total,
        "by_type": {r[0]: r[1] for r in by_type},
        "by_verdict": {r[0]: r[1] for r in by_verdict},
        "average_risk_score": round(float(avg_risk), 2),
    }


def delete_scan(scan_id: int) -> bool:
    with get_session() as conn:
        return conn.execute("DELETE FROM scan_history WHERE id = ?", (scan_id,)).rowcount > 0


def clear_history() -> int:
    with get_session() as conn:
        return conn.execute("DELETE FROM scan_history").rowcount
