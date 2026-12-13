"""
URLDetector: predicts whether a URL is likely phishing.

Uses the trained RandomForest model (models/phishing_url_model.pkl) when
available. If no model has been trained yet, falls back to a transparent
rule-based heuristic so the app remains usable end-to-end before ML
training data is supplied.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd

from config import config
from utils.url_features import extract_url_features, FEATURE_NAMES
from utils.validators import is_valid_url, normalize_url


class URLDetector:
    def __init__(self):
        self.model = None
        self._load_model()

    def _load_model(self):
        if config.URL_MODEL_PATH.exists():
            try:
                self.model = joblib.load(config.URL_MODEL_PATH)
            except Exception as exc:
                print(f"[URLDetector] Failed to load model: {exc}")
                self.model = None

    @property
    def using_ml_model(self) -> bool:
        return self.model is not None

    def analyze(self, url: str) -> dict:
        if not is_valid_url(url):
            return {
                "input": url,
                "valid": False,
                "error": "Not a syntactically valid URL.",
            }

        url = normalize_url(url)
        features = extract_url_features(url)

        if self.model is not None:
            vector = pd.DataFrame([features], columns=FEATURE_NAMES)
            proba = float(self.model.predict_proba(vector)[0][1])
            source = "ml_model"
        else:
            proba = self._heuristic_score(features)
            source = "heuristic_fallback"

        risk_score = round(proba * 100, 2)

        return {
            "input": url,
            "valid": True,
            "risk_score": risk_score,
            "verdict": self._verdict(risk_score),
            "confidence_source": source,
            "features": features,
            "triggered_signals": self._triggered_signals(features),
        }

    @staticmethod
    def _verdict(risk_score: float) -> str:
        if risk_score <= config.RISK_LOW_MAX:
            return "safe"
        if risk_score <= config.RISK_MEDIUM_MAX:
            return "suspicious"
        return "dangerous"

    @staticmethod
    def _heuristic_score(features: dict) -> float:
        """Transparent rule-based fallback, roughly calibrated to [0, 1]."""
        score = 0.0
        score += 0.25 if features["has_ip_address"] else 0
        score += 0.15 if features["has_at_symbol"] else 0
        score += 0.10 if not features["has_https"] else 0
        score += 0.15 if features["is_shortened"] else 0
        score += min(features["suspicious_word_count"] * 0.08, 0.24)
        score += 0.10 if features["num_subdomains"] >= 3 else 0
        score += 0.10 if features["url_length"] > 75 else 0
        score += 0.05 if features["num_hyphens"] >= 3 else 0
        score += 0.15 if features["suspicious_tld"] else 0
        score += 0.15 if features["brand_impersonation"] else 0
        return round(min(score, 1.0), 4)

    @staticmethod
    def _triggered_signals(features: dict) -> list:
        signals = []
        if features["has_ip_address"]:
            signals.append("URL uses a raw IP address instead of a domain name")
        if features["has_at_symbol"]:
            signals.append("URL contains an '@' symbol, which can mask the real destination")
        if not features["has_https"]:
            signals.append("Connection is not encrypted (no HTTPS)")
        if features["is_shortened"]:
            signals.append("URL uses a link-shortening service, hiding the real domain")
        if features["suspicious_word_count"] > 0:
            signals.append(
                f"Contains {features['suspicious_word_count']} phishing-associated keyword(s)"
            )
        if features["num_subdomains"] >= 3:
            signals.append("Unusually high number of subdomains")
        if features["url_length"] > 75:
            signals.append("Unusually long URL")
        if features["num_hyphens"] >= 3:
            signals.append("Multiple hyphens in the domain (common brand-impersonation trick)")
        if features["suspicious_tld"]:
            signals.append("Uses a top-level domain that is frequently abused for scams")
        if features["brand_impersonation"]:
            signals.append("Mentions a well-known brand/bank name, but the real domain is something else")
        return signals


url_detector = URLDetector()
