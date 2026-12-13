"""
Train a URL model specifically on URLs recovered from QR code images.

Usage:
    python ml/train_qr_url_model.py
    python ml/train_qr_url_model.py --limit 20000   # faster, fewer images per class

Dataset: samahsadiq/benign-and-malicious-qr-codes (Kaggle)
    https://www.kaggle.com/datasets/samahsadiq/benign-and-malicious-qr-codes
    ~200,000 QR code IMAGES (not a CSV) in two subfolders, encoding real
    URLs. Download and extract so the layout looks like:
        datasets/qr_codes/benign/*.png
        datasets/qr_codes/malicious/*.png
    (matching the dataset's own folder structure).

Why a separate model from the main phishing_url_model.pkl:
URLs distributed via QR codes skew differently than URLs typed/clicked
directly (e.g. heavier use of shorteners and tracking-redirect domains,
since the whole point of a QR code is to avoid typing a long URL) — so a
model trained specifically on this distribution can pick up on QR-specific
patterns the general model wouldn't see as often. It uses the exact same
feature pipeline (utils/url_features.py) as the main URL model, just a
different training corpus, and the same RandomForest architecture — so
the only thing that differs is what it learned from, which is also why
this is easy to compare against the general model with
ml/evaluate_models.py.

Produces:
    models/qr_url_model.pkl

Decoding ~200,000 images takes a while (each image goes through OpenCV's
QR detector) — expect this to run for several minutes to run on the full
dataset; use --limit while iterating.
"""

import sys
import argparse
from pathlib import Path
from typing import Optional

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

from config import config
from ml.feature_engineering import load_qr_code_image_dataset, build_url_feature_matrix


def _find_qr_image_dir() -> Optional[Path]:
    candidates = [
        config.DATASETS_DIR / "qr_codes",
        config.DATASETS_DIR / "benign-and-malicious-qr-codes",
    ]
    for c in candidates:
        if c.exists() and (c / "benign").exists() and (c / "malicious").exists():
            return c
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Max images to decode per class (benign/malicious). Omit for the full dataset."
    )
    args = parser.parse_args()

    qr_dir = _find_qr_image_dir()
    if not qr_dir:
        raise FileNotFoundError(
            "No QR code image dataset found. Expected "
            f"{config.DATASETS_DIR / 'qr_codes'}/benign/ and .../malicious/ "
            "subfolders of QR code images. Download: "
            "https://www.kaggle.com/datasets/samahsadiq/benign-and-malicious-qr-codes "
            "See datasets/README.md."
        )

    print(f"Using QR code image dataset: {qr_dir}")
    print("Decoding QR images back to their URL payloads (this is the slow step)...")
    df = load_qr_code_image_dataset(qr_dir, limit=args.limit)

    if len(df) < 20:
        raise ValueError(
            f"Only {len(df)} URLs were successfully decoded — too few to train on. "
            "Check that the dataset downloaded correctly and images aren't corrupted."
        )

    print(f"  {len(df)} URLs recovered ({df['label'].sum()} malicious / "
          f"{(df['label'] == 0).sum()} benign)")

    X = build_url_feature_matrix(df)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training RandomForestClassifier...")
    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    print("\nEvaluation on held-out test set:")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, y_pred, target_names=["benign", "malicious"]))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.QR_URL_MODEL_PATH)
    print(f"\nSaved model to {config.QR_URL_MODEL_PATH}")
    print(
        "\nThe QR code detector automatically uses this model for URL payloads "
        "once it exists — no code changes needed, just restart the app."
    )


if __name__ == "__main__":
    main()
