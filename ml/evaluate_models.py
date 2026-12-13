"""
Evaluate the trained models against held-out data and print a report.

Usage:
    python ml/evaluate_models.py --model url
    python ml/evaluate_models.py --model text
    python ml/evaluate_models.py --model conversation
    python ml/evaluate_models.py --model qr
    python ml/evaluate_models.py --model all
"""

import sys
import argparse
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from config import config
from ml.feature_engineering import build_url_feature_matrix
from ml.train_url_model import load_dataset as load_url_dataset_auto
from ml.train_text_model import load_dataset as load_text_dataset_auto
from ml.train_conversation_model import _find_conversation_csv
from ml.train_qr_url_model import _find_qr_image_dir
from ml.feature_engineering import load_scammer_conversation_dataset, load_qr_code_image_dataset


def evaluate_url_model():
    print("=" * 60)
    print("URL MODEL EVALUATION")
    print("=" * 60)

    if not config.URL_MODEL_PATH.exists():
        print(f"No trained model found at {config.URL_MODEL_PATH}. "
              "Run ml/train_url_model.py first.")
        return

    df = load_url_dataset_auto()
    X = build_url_feature_matrix(df)
    y = df["label"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = joblib.load(config.URL_MODEL_PATH)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred, target_names=["legitimate", "phishing"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")


def evaluate_text_model():
    print("=" * 60)
    print("TEXT MODEL EVALUATION")
    print("=" * 60)

    if not (config.TEXT_MODEL_PATH.exists() and config.VECTORIZER_PATH.exists()):
        print("No trained model/vectorizer found. Run ml/train_text_model.py first.")
        return

    df = load_text_dataset_auto()

    _, X_test_text, _, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    model = joblib.load(config.TEXT_MODEL_PATH)
    vectorizer = joblib.load(config.VECTORIZER_PATH)
    X_test = vectorizer.transform(X_test_text)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred, target_names=["legitimate", "scam"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")


def evaluate_conversation_model():
    print("=" * 60)
    print("CONVERSATION MODEL EVALUATION")
    print("=" * 60)

    if not (config.CONVERSATION_MODEL_PATH.exists() and config.CONVERSATION_VECTORIZER_PATH.exists()):
        print("No trained model/vectorizer found. Run ml/train_conversation_model.py first.")
        return

    csv_path = _find_conversation_csv()
    if not csv_path:
        print("No conversation dataset found to evaluate against. See datasets/README.md.")
        return

    df = load_scammer_conversation_dataset(csv_path)
    _, X_test_text, _, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    model = joblib.load(config.CONVERSATION_MODEL_PATH)
    vectorizer = joblib.load(config.CONVERSATION_VECTORIZER_PATH)
    X_test = vectorizer.transform(X_test_text)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred, target_names=["normal", "scam"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")


def evaluate_qr_url_model():
    print("=" * 60)
    print("QR-SPECIFIC URL MODEL EVALUATION")
    print("=" * 60)

    if not config.QR_URL_MODEL_PATH.exists():
        print(f"No trained model found at {config.QR_URL_MODEL_PATH}. "
              "Run ml/train_qr_url_model.py first.")
        return

    qr_dir = _find_qr_image_dir()
    if not qr_dir:
        print("No QR code image dataset found to evaluate against. See datasets/README.md.")
        return

    print("Decoding QR images (this is the slow step)...")
    df = load_qr_code_image_dataset(qr_dir, limit=5000)  # cap for a quick eval pass
    X = build_url_feature_matrix(df)
    y = df["label"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = joblib.load(config.QR_URL_MODEL_PATH)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred, target_names=["benign", "malicious"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=["url", "text", "conversation", "qr", "both", "all"], default="all"
    )
    args = parser.parse_args()

    # "both" kept for backward compatibility (used to mean url+text)
    run_url = args.model in ("url", "both", "all")
    run_text = args.model in ("text", "both", "all")
    run_conversation = args.model in ("conversation", "all")
    run_qr = args.model in ("qr", "all")

    if run_url:
        evaluate_url_model()
    if run_text:
        evaluate_text_model()
    if run_conversation:
        evaluate_conversation_model()
    if run_qr:
        evaluate_qr_url_model()
