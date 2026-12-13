"""Run all tests against a throw-away SQLite file so your real scan history is never touched."""
import os
import tempfile
from pathlib import Path

os.environ["DATABASE_PATH"] = str(Path(tempfile.mkdtemp(prefix="ssm_pytest_")) / "test.db")
os.environ["RATE_LIMIT_PER_MINUTE"] = "0"
