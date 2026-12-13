"""
Download the REAL public datasets (needs internet). Used by:  python run.py setup --real

Automatic : UCI SMS Spam Collection, PhiUSIIL Phishing URL Dataset (both from archive.ics.uci.edu)
Optional  : BothBosu/Scammer-Conversation, if the `datasets` package is installed
Manual    : QR code images (Kaggle needs a login) — see datasets/README.md

The bundled sample files are copied to datasets/sample/ first so nothing is lost.
Downloaded files use the same filenames, so training picks them up with no code changes.
"""

import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import csv

HERE = Path(__file__).resolve().parent

SMS_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
PHIUSIIL_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"


def _fetch(url: str) -> bytes:
    print(f"  downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 ScamSeMukti"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def _backup(name: str):
    src = HERE / name
    if src.exists():
        (HERE / "sample").mkdir(exist_ok=True)
        dst = HERE / "sample" / name
        if not dst.exists():
            shutil.copy2(src, dst)


def get_sms():
    print("[1/3] SMS Spam Collection")
    z = zipfile.ZipFile(io.BytesIO(_fetch(SMS_URL)))
    raw = z.read("SMSSpamCollection").decode("latin-1")
    _backup("spam.csv")
    with open(HERE / "spam.csv", "w", newline="", encoding="latin-1", errors="replace") as f:
        w = csv.writer(f)
        w.writerow(["v1", "v2"])
        for line in raw.splitlines():
            if "\t" in line:
                label, text = line.split("\t", 1)
                w.writerow([label.strip(), text.strip()])
    print("  saved datasets/spam.csv")


def get_phiusiil():
    print("[2/3] PhiUSIIL Phishing URL Dataset (~55 MB)")
    z = zipfile.ZipFile(io.BytesIO(_fetch(PHIUSIIL_URL)))
    member = next(n for n in z.namelist() if n.lower().endswith(".csv"))
    _backup("PhiUSIIL_Phishing_URL_Dataset.csv")
    with z.open(member) as src, open(HERE / "PhiUSIIL_Phishing_URL_Dataset.csv", "wb") as dst:
        shutil.copyfileobj(src, dst)
    print("  saved datasets/PhiUSIIL_Phishing_URL_Dataset.csv")


def get_conversations():
    print("[3/3] BothBosu/Scammer-Conversation")
    try:
        from datasets import load_dataset  # optional dependency
    except ImportError:
        print("  skipped (optional): `pip install datasets` then re-run, or see datasets/README.md. "
              "The bundled sample conversations are used meanwhile.")
        return
    ds = load_dataset("BothBosu/Scammer-Conversation")
    split = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]
    df = split.to_pandas()
    text_col = "dialogue" if "dialogue" in df.columns else "conversation"
    label_col = "labels" if "labels" in df.columns else "label"
    _backup("scammer_conversations.csv")
    df[[text_col, label_col]].rename(columns={text_col: "conversation", label_col: "label"}) \
        .to_csv(HERE / "scammer_conversations.csv", index=False)
    print("  saved datasets/scammer_conversations.csv")


def main():
    steps = (get_sms, get_phiusiil, get_conversations)
    failed = 0
    for step in steps:
        try:
            step()
        except Exception as exc:  # network down, URL moved, ...
            failed += 1
            print(f"  FAILED: {exc}\n  -> keeping the bundled sample data for this one.")
    print("\nQR images are not auto-downloaded (Kaggle login needed). Sample QR images stay in use.")
    return 1 if failed == len(steps) else 0


if __name__ == "__main__":
    sys.exit(main())
