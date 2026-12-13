"""
ConversationDetector: analyzes a multi-message conversation (romance scams,
pig-butchering/investment scams, job scams, tech-support/authority
impersonation) rather than a single message in isolation.

Why this is separate from MessageDetector:
These scams rely on a *sequence* — trust is built over several messages
before a payment request shows up. A single message pulled out of context
("Can you send me $200?") often doesn't look like much on its own; the
scam is visible in the shape of the whole conversation (affection/authority
language early, isolation/urgency, then a payment or crypto ask later).
This detector looks at that shape directly, on top of per-message scoring
reused from MessageDetector.

If models/conversation_scam_model.pkl + conversation_vectorizer.pkl exist
(trained via ml/train_conversation_model.py on the BothBosu/Scammer-
Conversation dataset — whole conversations labeled scam/not-scam), the
whole conversation's text is additionally scored by that trained
classifier, which tends to catch phrasing patterns the hand-written
keyword lists below don't. Without it, this detector runs purely on the
keyword/escalation heuristics and MessageDetector's own fallback — same
graceful-degrade pattern as every other detector in this project.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

try:
    import joblib
except ImportError:
    joblib = None

from config import config
from utils.conversation_features import (
    analyze_conversation_text,
    classify_scam_type,
    detect_escalation,
    parse_conversation,
    URL_REGEX,
)
from utils.validators import is_non_empty
from detectors.message_detector import message_detector

SCAM_TYPE_LABELS = {
    "romance": "Romance scam",
    "investment": "Investment / crypto ('pig-butchering') scam",
    "job": "Job scam",
    "tech_support_or_impersonation": "Tech support / authority impersonation scam",
    "none": "No specific scam pattern identified",
}


class ConversationDetector:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self._load_model()

    def _load_model(self):
        if config.CONVERSATION_MODEL_PATH.exists() and config.CONVERSATION_VECTORIZER_PATH.exists() and joblib:
            try:
                self.model = joblib.load(config.CONVERSATION_MODEL_PATH)
                self.vectorizer = joblib.load(config.CONVERSATION_VECTORIZER_PATH)
            except Exception as exc:
                print(f"[ConversationDetector] Failed to load trained model: {exc}")
                self.model = None
                self.vectorizer = None

    @property
    def using_ml_model(self) -> bool:
        return self.model is not None and self.vectorizer is not None

    def analyze(self, raw_text: str = None, messages: list = None) -> dict:
        """
        Accepts EITHER a raw pasted conversation (`raw_text`, one message
        per line, optional "Name:" prefixes) OR an already-split list of
        message strings (`messages`), in chronological order.
        """
        if messages is None:
            messages = parse_conversation(raw_text or "")

        messages = [m for m in messages if is_non_empty(m)]
        if len(messages) == 0:
            return {"valid": False, "error": "No messages found to analyze."}

        full_text = " ".join(messages)
        full_text_lower = full_text.lower()

        signals = analyze_conversation_text(full_text_lower)
        scam_type = classify_scam_type(signals)
        escalation = detect_escalation(messages)

        # Reuse the single-message scam-text model/heuristic on the most
        # recent few messages (where a payment ask is most likely to land).
        tail = " ".join(messages[-5:])
        per_message_result = message_detector.analyze(tail)
        per_message_score = per_message_result.get("risk_score", 0) if per_message_result.get("valid") else 0

        keyword_hit_count = sum(len(v) for v in signals.values())
        keyword_score = min(keyword_hit_count * 8, 70)
        escalation_bonus = 25 if escalation else 0

        if self.using_ml_model:
            ml_proba = float(self.model.predict_proba(self.vectorizer.transform([full_text]))[0][1])
            ml_score = round(ml_proba * 100, 2)
            confidence_source = "ml_model"
        else:
            ml_score = None
            confidence_source = "heuristic_fallback"

        # Take the strongest of the independent signals rather than
        # averaging them — a clear category match (e.g. 5+ investment-scam
        # phrases), or a confident trained-model score, shouldn't get
        # diluted just because another signal didn't fire.
        candidates = [per_message_score, keyword_score]
        if ml_score is not None:
            candidates.append(ml_score)
        base_score = max(candidates)
        risk_score = round(min(base_score + escalation_bonus, 100), 2)

        flagged_messages = self._flag_messages(messages)
        embedded_urls = URL_REGEX.findall(full_text)

        return {
            "valid": True,
            "input": full_text,
            "message_count": len(messages),
            "risk_score": risk_score,
            "verdict": self._verdict(risk_score),
            "confidence_source": confidence_source,
            "ml_score": ml_score,
            "scam_type": scam_type,
            "scam_type_label": SCAM_TYPE_LABELS.get(scam_type, "Unknown"),
            "escalation_pattern_detected": escalation,
            "signals": signals,
            "triggered_signals": self._triggered_signals(signals, escalation, scam_type),
            "flagged_messages": flagged_messages,
            "embedded_urls": embedded_urls,
            "tail_analysis": per_message_result,
        }

    @staticmethod
    def _verdict(risk_score: float) -> str:
        if risk_score <= config.RISK_LOW_MAX:
            return "safe"
        if risk_score <= config.RISK_MEDIUM_MAX:
            return "suspicious"
        return "dangerous"

    @staticmethod
    def _flag_messages(messages: list) -> list:
        """Return the indices/text of individual messages containing a
        payment/urgency ask — usually the messages worth screenshotting."""
        from utils.conversation_features import PAYMENT_REQUEST_WORDS, ISOLATION_SECRECY_WORDS
        flagged = []
        for i, m in enumerate(messages):
            m_lower = m.lower()
            hits = [w for w in PAYMENT_REQUEST_WORDS + ISOLATION_SECRECY_WORDS if w in m_lower]
            if hits:
                flagged.append({"index": i, "text": m, "matched": hits})
        return flagged

    @staticmethod
    def _triggered_signals(signals: dict, escalation: bool, scam_type: str) -> list:
        out = []
        if escalation:
            out.append(
                "Classic scam build-up pattern: trust/authority language early in the "
                "conversation, followed by a money or urgency request later"
            )
        if signals["romance_trust_hits"]:
            out.append(f"Intense affection language early on: {', '.join(signals['romance_trust_hits'][:3])}")
        if signals["romance_avoidance_hits"]:
            out.append(f"Avoids video calls/in-person verification: {', '.join(signals['romance_avoidance_hits'][:3])}")
        if signals["investment_hits"]:
            out.append(f"Investment-scam language: {', '.join(signals['investment_hits'][:3])}")
        if signals["job_hits"]:
            out.append(f"Job-scam language: {', '.join(signals['job_hits'][:3])}")
        if signals["authority_hits"]:
            out.append(f"Impersonates an authority/institution: {', '.join(signals['authority_hits'][:3])}")
        if signals["isolation_hits"]:
            out.append("Asks you to keep the conversation secret from family/friends")
        if signals["platform_migration_hits"]:
            out.append("Pushes to move the conversation to another app")
        if signals["payment_request_hits"]:
            out.append(f"Requests money/payment: {', '.join(signals['payment_request_hits'][:3])}")
        return out


conversation_detector = ConversationDetector()
