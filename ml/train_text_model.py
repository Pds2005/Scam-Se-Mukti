"""
Train the scam/phishing message text classifier.

Usage:
    python ml/train_text_model.py

Dataset auto-detection, in priority order:
  1. datasets/spam.csv  (the standard UCI/Kaggle SMS Spam Collection filename
     — columns "v1"/"v2", latin-1 encoded). Any CSV in datasets/ containing
     "spam" in its filename is also accepted.
  2. datasets/scam_messages.csv  (generic "text","label" CSV)

Produces:
    models/scam_text_model.pkl
    models/vectorizer.pkl
"""

import sys
from pathlib import Path
from typing import Optional

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

from config import config
from ml.feature_engineering import load_sms_spam_dataset, load_text_dataset


def _find_sms_spam_csv() -> Optional[Path]:
    candidates = [
        config.DATASETS_DIR / "spam.csv",
        config.DATASETS_DIR / "SMSSpamCollection.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    for p in config.DATASETS_DIR.glob("*.csv"):
        if "spam" in p.name.lower():
            return p
    return None


def load_dataset():
    sms_csv = _find_sms_spam_csv()
    if sms_csv:
        print(f"Using SMS Spam Collection dataset: {sms_csv.name}")
        return load_sms_spam_dataset(sms_csv)

    generic_csv = config.DATASETS_DIR / "scam_messages.csv"
    if generic_csv.exists():
        print("Using generic text/label dataset (scam_messages.csv)")
        return load_text_dataset(generic_csv)

    raise FileNotFoundError(
        "No text dataset found. Place the SMS Spam Collection CSV at "
        f"{config.DATASETS_DIR / 'spam.csv'} "
        "(download: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset), "
        "or provide datasets/scam_messages.csv with 'text'/'label' columns. "
        "See datasets/README.md."
    )


def main():
    print("Loading dataset...")
    df = load_dataset()
    print(f"  {len(df)} messages loaded ({df['label'].sum()} scam/spam / "
          f"{(df['label'] == 0).sum()} legitimate)")

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    print("Fitting TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    print("Training LogisticRegression classifier...")
    model = LogisticRegression(
        max_iter=1000, class_weight="balanced", C=1.0, random_state=42
    )
    model.fit(X_train, y_train)

    print("\nEvaluation on held-out test set:")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, y_pred, target_names=["legitimate", "scam"]))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.TEXT_MODEL_PATH)
    joblib.dump(vectorizer, config.VECTORIZER_PATH)
    print(f"\nSaved model to {config.TEXT_MODEL_PATH}")
    print(f"Saved vectorizer to {config.VECTORIZER_PATH}")


if __name__ == "__main__":
    main()
