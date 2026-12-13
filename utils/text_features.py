"""
Lightweight, human-interpretable text features used for explainability.
The main scam-text classifier itself relies on a TF-IDF vectorizer
(see ml/train_text_model.py); these helpers are used to explain *why*
a message was flagged, and as a rule-based fallback when no trained
model is available.
"""

import re

URGENCY_WORDS = [
    "urgent", "immediately", "act now", "verify your account", "suspended",
    "act fast", "limited time", "expire", "final notice", "action required",
    "click here", "confirm now", "restricted", "unauthorized", "locked",
]

MONEY_WORDS = [
    "won", "winner", "prize", "lottery", "reward", "claim", "cash",
    "free gift", "bitcoin", "wire transfer", "gift card", "refund",
    "inheritance", "payment", "invoice",
]

CREDENTIAL_WORDS = [
    "password", "ssn", "social security", "otp", "pin", "cvv",
    "bank account", "login credentials", "verify your identity",
]

URL_REGEX = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
PHONE_REGEX = re.compile(r"\b(\+?\d{1,3}[\s-]?)?(\(?\d{2,4}\)?[\s-]?){2,4}\d{2,4}\b")


def extract_text_signals(text: str) -> dict:
    """Return interpretable, rule-based signals for a message/email body."""
    text = text or ""
    lower = text.lower()

    urgency_hits = [w for w in URGENCY_WORDS if w in lower]
    money_hits = [w for w in MONEY_WORDS if w in lower]
    credential_hits = [w for w in CREDENTIAL_WORDS if w in lower]
    urls_found = URL_REGEX.findall(text)
    phone_found = PHONE_REGEX.findall(text)

    exclamations = text.count("!")
    all_caps_words = len(re.findall(r"\b[A-Z]{3,}\b", text))

    return {
        "urgency_hits": urgency_hits,
        "money_hits": money_hits,
        "credential_hits": credential_hits,
        "num_urls": len(urls_found),
        "urls": urls_found,
        "has_phone_number": bool(phone_found),
        "exclamation_count": exclamations,
        "all_caps_word_count": all_caps_words,
        "length": len(text),
    }


def rule_based_scam_score(text: str) -> float:
    """
    Fallback heuristic score (0-1) when no trained model is available.
    Not a substitute for the ML model — used only as a graceful degrade.
    """
    signals = extract_text_signals(text)
    score = 0.0
    score += min(len(signals["urgency_hits"]) * 0.12, 0.36)
    score += min(len(signals["money_hits"]) * 0.10, 0.30)
    score += min(len(signals["credential_hits"]) * 0.15, 0.30)
    score += min(signals["num_urls"] * 0.08, 0.16)
    score += 0.05 if signals["exclamation_count"] >= 3 else 0
    score += 0.05 if signals["all_caps_word_count"] >= 2 else 0
    return round(min(score, 1.0), 4)
