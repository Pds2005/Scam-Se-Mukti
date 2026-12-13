"""
MessageDetector: predicts whether a text message (SMS, chat, etc.) is a scam.

Uses the trained TF-IDF + LogisticRegression pipeline
(models/scam_text_model.pkl + models/vectorizer.pkl) when available.
Falls back to a transparent rule-based heuristic otherwise.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib

from config import config
from utils.text_features import extract_text_signals, rule_based_scam_score
from utils.validators import sanitize_text, is_non_empty
from detectors.url_detector import url_detector


class MessageDetector:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self._load_model()

    def _load_model(self):
        if config.TEXT_MODEL_PATH.exists() and config.VECTORIZER_PATH.exists():
            try:
                self.model = joblib.load(config.TEXT_MODEL_PATH)
                self.vectorizer = joblib.load(config.VECTORIZER_PATH)
            except Exception as exc:
                print(f"[MessageDetector] Failed to load model: {exc}")
                self.model = None
                self.vectorizer = None

    @property
    def using_ml_model(self) -> bool:
        return self.model is not None and self.vectorizer is not None

    def analyze(self, text: str) -> dict:
        text = sanitize_text(text)
        if not is_non_empty(text):
            return {"input": text, "valid": False, "error": "Message text is empty."}

        signals = extract_text_signals(text)

        if self.using_ml_model:
            vector = self.vectorizer.transform([text])
            proba = float(self.model.predict_proba(vector)[0][1])
            source = "ml_model"
        else:
            proba = rule_based_scam_score(text)
            source = "heuristic_fallback"

        url_findings = [url_detector.analyze(u) for u in signals["urls"]]
        max_url_risk = max(
            (f["risk_score"] for f in url_findings if f.get("valid")), default=0
        )

        combined = max(proba * 100, 0.6 * proba * 100 + 0.4 * max_url_risk)
        risk_score = round(min(combined, 100), 2)

        return {
            "input": text,
            "valid": True,
            "risk_score": risk_score,
            "verdict": self._verdict(risk_score),
            "confidence_source": source,
            "signals": signals,
            "embedded_url_findings": url_findings,
            "triggered_signals": self._triggered_signals(signals),
        }

    @staticmethod
    def _verdict(risk_score: float) -> str:
        if risk_score <= config.RISK_LOW_MAX:
            return "safe"
        if risk_score <= config.RISK_MEDIUM_MAX:
            return "suspicious"
        return "dangerous"

    @staticmethod
    def _triggered_signals(signals: dict) -> list:
        out = []
        if signals["urgency_hits"]:
            out.append(f"Urgency language detected: {', '.join(signals['urgency_hits'][:4])}")
        if signals["money_hits"]:
            out.append(f"Money/prize bait detected: {', '.join(signals['money_hits'][:4])}")
        if signals["credential_hits"]:
            out.append(f"Requests sensitive credentials: {', '.join(signals['credential_hits'][:4])}")
        if signals["num_urls"] > 0:
            out.append(f"Contains {signals['num_urls']} embedded link(s)")
        if signals["has_phone_number"]:
            out.append("Contains a phone number (common in callback scams)")
        if signals["exclamation_count"] >= 3:
            out.append("Excessive exclamation marks")
        if signals["all_caps_word_count"] >= 2:
            out.append("Multiple ALL-CAPS words (pressure tactic)")
        return out


message_detector = MessageDetector()
