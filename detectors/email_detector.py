"""
EmailDetector: analyzes an email (sender, subject, body) for phishing indicators.
"""

import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.validators import sanitize_text, is_non_empty
from detectors.message_detector import message_detector

FREEMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "aol.com",
    "protonmail.com", "icloud.com", "mail.com",
}

BRAND_KEYWORDS = [
    "paypal", "amazon", "microsoft", "apple", "netflix", "bank", "irs",
    "fedex", "ups", "dhl", "google", "facebook", "instagram", "linkedin",
]

EMAIL_ADDR_REGEX = re.compile(r"[^<@\s]+@[^>@\s]+\.[^>@\s]+")


class EmailDetector:
    def analyze(self, sender: str, subject: str, body: str, reply_to: str = "") -> dict:
        sender = (sender or "").strip()
        subject = sanitize_text(subject or "")
        body = sanitize_text(body or "")
        reply_to = (reply_to or "").strip()

        if not is_non_empty(sender) and not is_non_empty(body):
            return {"valid": False, "error": "Provide at least a sender and/or body."}

        header_flags = self._analyze_headers(sender, reply_to)

        body_result = message_detector.analyze(f"{subject}\n{body}") if is_non_empty(body) else None
        body_score = body_result["risk_score"] if body_result and body_result.get("valid") else 0

        header_score = min(len(header_flags) * 20, 60)

        risk_score = round(min(0.7 * body_score + 0.3 * header_score if body_result else header_score, 100), 2)
        if not body_result:
            risk_score = round(min(header_score * 1.5, 100), 2)

        return {
            "valid": True,
            "sender": sender,
            "subject": subject,
            "risk_score": risk_score,
            "verdict": self._verdict(risk_score),
            "header_flags": header_flags,
            "body_analysis": body_result,
        }

    @staticmethod
    def _verdict(risk_score: float) -> str:
        from config import config
        if risk_score <= config.RISK_LOW_MAX:
            return "safe"
        if risk_score <= config.RISK_MEDIUM_MAX:
            return "suspicious"
        return "dangerous"

    def _analyze_headers(self, sender: str, reply_to: str) -> list:
        flags = []
        match = EMAIL_ADDR_REGEX.search(sender)
        sender_addr = match.group(0).lower() if match else sender.lower()
        sender_domain = sender_addr.split("@")[-1] if "@" in sender_addr else ""

        display_name = sender.split("<")[0].strip().lower() if "<" in sender else ""

        if display_name and sender_domain in FREEMAIL_DOMAINS:
            for brand in BRAND_KEYWORDS:
                if brand in display_name:
                    flags.append(
                        f"Display name references '{brand}' but the email is sent "
                        f"from a free consumer email domain ({sender_domain})"
                    )
                    break

        for brand in BRAND_KEYWORDS:
            if brand in sender_domain and sender_domain not in (f"{brand}.com",):
                if re.search(rf"{brand}[-.]|[-.]{brand}", sender_domain):
                    flags.append(
                        f"Sender domain '{sender_domain}' resembles but doesn't match "
                        f"the official '{brand}.com' domain"
                    )

        if reply_to:
            reply_match = EMAIL_ADDR_REGEX.search(reply_to)
            reply_addr = reply_match.group(0).lower() if reply_match else reply_to.lower()
            reply_domain = reply_addr.split("@")[-1] if "@" in reply_addr else ""
            if reply_domain and sender_domain and reply_domain != sender_domain:
                flags.append(
                    f"Reply-To domain ({reply_domain}) differs from sender domain "
                    f"({sender_domain}) — replies are redirected elsewhere"
                )

        return flags


email_detector = EmailDetector()
