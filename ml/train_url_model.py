"""
Train the phishing-URL detection model.

Usage:
    python ml/train_url_model.py

Dataset auto-detection, in priority order:
  1. datasets/PhiUSIIL_Phishing_URL_Dataset.csv  (recommended — see README)
     Any CSV in datasets/ whose name contains "phiusiil" (case-insensitive)
     is also accepted.
  2. datasets/phishing_urls.csv + datasets/legitimate_urls.csv  (legacy
     two-file format, for custom datasets with a plain "url" column)

Produces:
    models/phishing_url_model.pkl
"""

import sys
from pathlib import Path
from typing import Optional

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

from config import config
from ml.feature_engineering import (
    load_phiusiil_dataset,
    load_url_dataset,
    build_url_feature_matrix,
)


def _find_phiusiil_csv() -> Optional[Path]:
    candidates = [
        config.DATASETS_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv",
        config.DATASETS_DIR / "phiusiil.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    # Fallback: any CSV in datasets/ with "phiusiil" in the filename
    for p in config.DATASETS_DIR.glob("*.csv"):
        if "phiusiil" in p.name.lower():
            return p
    return None


def load_dataset() -> "pd.DataFrame":  # noqa: F821
    phiusiil_csv = _find_phiusiil_csv()
    if phiusiil_csv:
        print(f"Using PhiUSIIL dataset: {phiusiil_csv.name}")
        return load_phiusiil_dataset(phiusiil_csv)

    phishing_csv = config.DATASETS_DIR / "phishing_urls.csv"
    legit_csv = config.DATASETS_DIR / "legitimate_urls.csv"
    if phishing_csv.exists() and legit_csv.exists():
        print("Using legacy two-file format (phishing_urls.csv / legitimate_urls.csv)")
        return load_url_dataset(phishing_csv, legit_csv)

    raise FileNotFoundError(
        "No URL dataset found. Place the PhiUSIIL CSV at "
        f"{config.DATASETS_DIR / 'PhiUSIIL_Phishing_URL_Dataset.csv'} "
        "(download: https://archive.ics.uci.edu/dataset/967), or provide "
        "datasets/phishing_urls.csv + datasets/legitimate_urls.csv. "
        "See datasets/README.md."
    )


def main():
    print("Loading dataset...")
    df = load_dataset()
    print(f"  {len(df)} URLs loaded ({df['label'].sum()} phishing / "
          f"{(df['label'] == 0).sum()} legitimate)")

    print("Extracting features...")
    X = build_url_feature_matrix(df)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training RandomForestClassifier...")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    print("\nEvaluation on held-out test set:")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, y_pred, target_names=["legitimate", "phishing"]))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

    feature_importance = sorted(
        zip(X.columns, model.feature_importances_), key=lambda x: -x[1]
    )
    print("\nTop 10 most important features:")
    for name, importance in feature_importance[:10]:
        print(f"  {name:<25} {importance:.4f}")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.URL_MODEL_PATH)
    print(f"\nSaved model to {config.URL_MODEL_PATH}")


if __name__ == "__main__":
    main()
