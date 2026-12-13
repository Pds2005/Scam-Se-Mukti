"""
Train the conversation-level scam classifier.

Usage:
    python ml/train_conversation_model.py

Dataset: BothBosu/Scammer-Conversation (Hugging Face)
    https://huggingface.co/datasets/BothBosu/Scammer-Conversation
    Download the CSV (Files and versions tab, or via the `datasets` library
    and export to CSV) and save as:
        datasets/scammer_conversations.csv
    Columns: "conversation" (full multi-turn text), "label" (1=scam, 0=normal).
    Any CSV in datasets/ containing "conversation" in its filename is also
    auto-detected.

Produces:
    models/conversation_scam_model.pkl
    models/conversation_vectorizer.pkl

This trains on the WHOLE conversation text at once (TF-IDF over the full
thread), which is a different signal than the hand-written keyword/
escalation heuristics in detectors/conversation_detector.py — the two are
blended at inference time, with this model used when available.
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
from ml.feature_engineering import load_scammer_conversation_dataset


def _find_conversation_csv() -> Optional[Path]:
    candidates = [config.DATASETS_DIR / "scammer_conversations.csv"]
    for c in candidates:
        if c.exists():
            return c
    for p in config.DATASETS_DIR.glob("*.csv"):
        if "conversation" in p.name.lower():
            return p
    return None


def main():
    csv_path = _find_conversation_csv()
    if not csv_path:
        raise FileNotFoundError(
            "No conversation dataset found. Place the BothBosu/Scammer-Conversation "
            f"CSV at {config.DATASETS_DIR / 'scammer_conversations.csv'}. "
            "Download: https://huggingface.co/datasets/BothBosu/Scammer-Conversation "
            "See datasets/README.md."
        )

    print(f"Using dataset: {csv_path.name}")
    df = load_scammer_conversation_dataset(csv_path)
    print(f"  {len(df)} conversations loaded ({df['label'].sum()} scam / "
          f"{(df['label'] == 0).sum()} normal)")

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    print("Fitting TF-IDF vectorizer (full conversation text)...")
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
    print(classification_report(y_test, y_pred, target_names=["normal", "scam"]))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.CONVERSATION_MODEL_PATH)
    joblib.dump(vectorizer, config.CONVERSATION_VECTORIZER_PATH)
    print(f"\nSaved model to {config.CONVERSATION_MODEL_PATH}")
    print(f"Saved vectorizer to {config.CONVERSATION_VECTORIZER_PATH}")


if __name__ == "__main__":
    main()
