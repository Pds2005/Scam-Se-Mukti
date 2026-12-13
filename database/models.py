"""
Row <-> dict helpers for the scan_history table (SQLite).
"""

import json
from datetime import datetime, timezone


def now_iso() -> str:
    """Naive-UTC ISO timestamp (what the UI's time_ago filter expects)."""
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")


def row_to_dict(row) -> dict:
    details = row["details"]
    try:
        details = json.loads(details) if details else None
    except (TypeError, ValueError):
        details = None
    return {
        "id": row["id"],
        "scan_type": row["scan_type"],
        "input_summary": row["input_summary"],
        "risk_score": row["risk_score"],
        "verdict": row["verdict"],
        "details": details,
        "created_at": row["created_at"],
    }
