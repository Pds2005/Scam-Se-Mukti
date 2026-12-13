"""
EXPERIMENTAL / SUPPLEMENTARY — trains on the classic UCI "Phishing Websites"
Dataset (UCI #327, ~11,055 rows, 30 pre-computed categorical features).

WHY THIS IS A SEPARATE SCRIPT, NOT MERGED INTO train_url_model.py
-------------------------------------------------------------------
This dataset does NOT contain the raw URL string — only already-engineered
features such as having_IP_Address, URL_Length (bucketed -1/0/1),
SSLfinal_State, Domain_registration_length, web_traffic, Page_Rank, and
Google_Index. Several of those require live page scraping, WHOIS lookups,
or third-party ranking APIs (web traffic rank, PageRank) that this project
does not implement for live inference. Because there's no URL text to
re-run utils/url_features.py on, these rows cannot be folded into the
main phishing_url_model.pkl pipeline without either fabricating values
for the missing lexical features or silently zero-filling them — both of
which would quietly degrade that model without any visible warning.

So: this script trains a SEPARATE model (models/phishing_url_model_legacy.pkl)
directly on the dataset's own native features, for experimentation /
comparison only. It is NOT loaded by detectors/url_detector.py or the Flask
app. Wiring it into live inference would require re-implementing this
dataset's exact feature-engineering rules (e.g. SSL state, domain
registration length via WHOIS, redirect/anchor/iframe analysis via HTML
parsing) as a live feature extractor — a meaningful chunk of extra work
intentionally left out of this project's scope rather than guessed at.

Usage:
    python ml/train_url_model_legacy.py

Expects:
    datasets/phishing_websites_uci.csv  (or any CSV in datasets/ whose name
    contains "phishing_websites" or "uci327")

    Download: https://archive.ics.uci.edu/dataset/327/phishing+websites
    Target column is commonly named "Result" or "class" (-1 = phishing,
    1 = legitimate, 0 = suspicious where present — this script auto-detects
    the column and label values rather than assuming a specific encoding,
    since it trains directly on whatever numeric codes the file uses).

Produces:
    models/phishing_url_model_legacy.pkl
"""

import sys
from pathlib import Path
from typing import Optional

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

from config import config

TARGET_COLUMN_CANDIDATES = ["result", "class", "label"]
LEGACY_MODEL_PATH = config.MODELS_DIR / "phishing_url_model_legacy.pkl"


def _find_legacy_csv() -> Optional[Path]:
    candidates = [
        config.DATASETS_DIR / "phishing_websites_uci.csv",
        config.DATASETS_DIR / "PhishingData.csv",
        config.DATASETS_DIR / "Phishing_Legitimate_full.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    for p in config.DATASETS_DIR.glob("*.csv"):
        name = p.name.lower()
        if "phishing_websites" in name or "uci327" in name:
            return p
    return None


def main():
    csv_path = _find_legacy_csv()
    if not csv_path:
        raise FileNotFoundError(
            "No legacy UCI Phishing Websites CSV found. Place it at "
            f"{config.DATASETS_DIR / 'phishing_websites_uci.csv'}. "
            "Download: https://archive.ics.uci.edu/dataset/327/phishing+websites"
        )

    print(f"Using legacy UCI Phishing Websites dataset: {csv_path.name}")
    df = pd.read_csv(csv_path)

    cols_lower = {c.lower(): c for c in df.columns}
    target_col = next((cols_lower[c] for c in TARGET_COLUMN_CANDIDATES if c in cols_lower), None)
    if not target_col:
        raise ValueError(
            f"Could not find a target column (expected one of {TARGET_COLUMN_CANDIDATES}). "
            f"Found: {list(df.columns)}"
        )

    # Drop any obvious ID column; everything else is treated as a numeric feature.
    feature_cols = [c for c in df.columns if c != target_col and df[c].dtype != object]
    if "id" in cols_lower:
        feature_cols = [c for c in feature_cols if c != cols_lower["id"]]

    X = df[feature_cols].fillna(0)
    y = df[target_col]

    print(f"  {len(df)} rows, {len(feature_cols)} native features, "
          f"target column: '{target_col}'")
    print(f"  Label distribution:\n{y.value_counts().to_string()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training RandomForestClassifier on native legacy features...")
    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    print("\nEvaluation on held-out test set:")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    try:
        # Only valid for binary targets; this dataset sometimes has 3 classes
        # (phishing/suspicious/legitimate), in which case AUC is skipped.
        if y.nunique() == 2:
            proba = model.predict_proba(X_test)
            pos_label_idx = list(model.classes_).index(y.max())
            print(f"ROC-AUC: {roc_auc_score(y_test, proba[:, pos_label_idx]):.4f}")
    except Exception as exc:
        print(f"(Skipped ROC-AUC: {exc})")

    feature_importance = sorted(
        zip(feature_cols, model.feature_importances_), key=lambda x: -x[1]
    )
    print("\nTop 10 most important native features:")
    for name, importance in feature_importance[:10]:
        print(f"  {name:<30} {importance:.4f}")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": feature_cols}, LEGACY_MODEL_PATH)
    print(f"\nSaved experimental model to {LEGACY_MODEL_PATH}")
    print(
        "\nNote: this model is NOT used by the live app/detectors, since it "
        "requires this dataset's own live feature extraction (SSL state, "
        "WHOIS domain age, HTML anchor/iframe analysis, etc.), which isn't "
        "implemented. See this file's module docstring for why."
    )


if __name__ == "__main__":
    main()
