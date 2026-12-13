#!/usr/bin/env python
"""
Scam Se Mukti — one entry point for everything.

    python run.py setup          # create sample data (if missing) + train all 4 models + init DB
    python run.py setup --real   # same, but first download the real public datasets (internet)
    python run.py test           # self-test: models, detectors, pages, database  (no pytest needed)
    python run.py start          # run the web app on http://localhost:5000
    python run.py all            # setup + test + start

Options for start:  --host 0.0.0.0  --port 5000
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def _run(args, title):
    print(f"\n=== {title} ===")
    t = time.time()
    code = subprocess.call([sys.executable, *args], cwd=ROOT)
    if code != 0:
        print(f"!! step failed: {title}")
        sys.exit(code)
    print(f"(done in {time.time() - t:.1f}s)")


def cmd_setup(real: bool = False):
    if real:
        _run(["datasets/download_real.py"], "Downloading real datasets")
    _run(["datasets/generate_sample_data.py"], "Preparing sample data (skips files that already exist)")
    _run(["ml/train_url_model.py"], "Training URL model")
    _run(["ml/train_text_model.py"], "Training SMS/message model")
    _run(["ml/train_conversation_model.py"], "Training conversation model")
    _run(["ml/train_qr_url_model.py", "--limit", "20000"], "Training QR-URL model")
    _run(["database/database.py"], "Initialising SQLite database")
    print("\nSetup complete.  Next:  python run.py test   then   python run.py start")


def cmd_test():
    _run(["selftest.py"], "Self-test")


def cmd_start(host: str, port: int):
    from config import config
    from app import app
    print(f"\nScam Se Mukti running at http://{'localhost' if host in ('0.0.0.0', '127.0.0.1') else host}:{port}")
    try:
        from waitress import serve
        serve(app, host=host, port=port, threads=8)
    except ImportError:
        print("(waitress not installed — using Flask's built-in server; fine for demos)")
        app.run(host=host, port=port, debug=config.DEBUG)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["setup", "test", "start", "all"])
    ap.add_argument("--real", action="store_true", help="download real datasets first (setup/all)")
    ap.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.getenv("PORT", "5000")))
    a = ap.parse_args()

    if a.command in ("setup", "all"):
        cmd_setup(a.real)
    if a.command in ("test", "all"):
        cmd_test()
    if a.command in ("start", "all"):
        cmd_start(a.host, a.port)


if __name__ == "__main__":
    main()
