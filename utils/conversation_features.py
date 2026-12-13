"""
Pattern libraries and signal extraction for multi-message conversation scam
detection (romance scams, pig-butchering/investment scams, job scams, tech
support / authority-impersonation scams).

Unlike a single phishing message, these scams rely on a *sequence*: trust
is built over several messages before a payment request appears. So in
addition to per-category keyword hits, this module looks for the
escalation pattern itself — trust/affection language concentrated early,
followed by a payment/urgency ask later — which is a stronger signal than
either half alone.
"""

import re

# ---------------------------------------------------------------------------
# Category keyword banks
# ---------------------------------------------------------------------------

ROMANCE_TRUST_WORDS = [
    "soulmate", "my love", "my dear", "my queen", "my king", "destiny",
    "never felt this way", "god brought us together", "i love you",
    "can't stop thinking about you", "trust me", "only you understand me",
]

ROMANCE_AVOIDANCE_WORDS = [
    "camera is broken", "camera doesn't work", "can't video call",
    "working on an oil rig", "deployed overseas", "military deployment",
    "stationed abroad", "widower", "my wife passed away", "lost my wife",
    "can't talk on the phone right now",
]

INVESTMENT_WORDS = [
    "guaranteed returns", "double your money", "risk-free investment",
    "exclusive investment opportunity", "crypto trading platform",
    "trading signals", "withdrawal fee", "release your funds",
    "tax to release funds", "limited spots", "act now", "vip account",
    "investment manager", "profit guaranteed",
]

JOB_SCAM_WORDS = [
    "work from home", "no experience needed", "send your bank details",
    "purchase equipment yourself", "we'll reimburse you", "processing fee",
    "training materials", "send gift cards for training", "hiring immediately",
    "easy money", "be your own boss",
]

AUTHORITY_IMPERSONATION_WORDS = [
    "irs", "internal revenue service", "your computer has a virus",
    "call this number immediately", "account will be suspended",
    "verify your identity now", "law enforcement", "warrant for your arrest",
    "social security number has been suspended", "remote access",
    "teamviewer", "anydesk", "final notice",
]

ISOLATION_SECRECY_WORDS = [
    "don't tell your family", "don't tell anyone", "keep this between us",
    "this is our secret", "don't tell your friends", "trust no one but me",
]

PLATFORM_MIGRATION_WORDS = [
    "let's talk on whatsapp", "let's talk on telegram", "message me on signal",
    "add me on whatsapp", "text me directly at",
]

PAYMENT_REQUEST_WORDS = [
    "send money", "wire transfer", "western union", "moneygram",
    "gift card", "itunes card", "google play card", "bitcoin", "crypto wallet",
    "cash app", "zelle", "venmo me", "customs fee", "processing fee",
    "medical emergency", "stuck at the airport", "send funds",
]

CATEGORY_KEYWORDS = {
    "romance": ROMANCE_TRUST_WORDS + ROMANCE_AVOIDANCE_WORDS,
    "investment": INVESTMENT_WORDS,
    "job": JOB_SCAM_WORDS,
    "tech_support_or_impersonation": AUTHORITY_IMPERSONATION_WORDS,
}

URL_REGEX = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)


def _find_hits(text_lower: str, word_list: list) -> list:
    return [w for w in word_list if w in text_lower]


def analyze_conversation_text(full_text_lower: str) -> dict:
    """Whole-conversation keyword signal extraction (category-agnostic)."""
    return {
        "romance_trust_hits": _find_hits(full_text_lower, ROMANCE_TRUST_WORDS),
        "romance_avoidance_hits": _find_hits(full_text_lower, ROMANCE_AVOIDANCE_WORDS),
        "investment_hits": _find_hits(full_text_lower, INVESTMENT_WORDS),
        "job_hits": _find_hits(full_text_lower, JOB_SCAM_WORDS),
        "authority_hits": _find_hits(full_text_lower, AUTHORITY_IMPERSONATION_WORDS),
        "isolation_hits": _find_hits(full_text_lower, ISOLATION_SECRECY_WORDS),
        "platform_migration_hits": _find_hits(full_text_lower, PLATFORM_MIGRATION_WORDS),
        "payment_request_hits": _find_hits(full_text_lower, PAYMENT_REQUEST_WORDS),
    }


def classify_scam_type(signals: dict) -> str:
    """Pick the archetype with the strongest signal, or 'unknown'/'none'."""
    counts = {
        "romance": len(signals["romance_trust_hits"]) + len(signals["romance_avoidance_hits"]),
        "investment": len(signals["investment_hits"]),
        "job": len(signals["job_hits"]),
        "tech_support_or_impersonation": len(signals["authority_hits"]),
    }
    best = max(counts, key=counts.get)
    if counts[best] == 0:
        return "none"
    return best


def detect_escalation(messages: list) -> bool:
    """
    True if trust/affection/authority language is concentrated in the first
    half of the conversation and a payment/money ask appears in the second
    half — the classic scam build-up-then-ask shape.
    """
    if len(messages) < 4:
        return False

    midpoint = len(messages) // 2
    first_half = " ".join(m.lower() for m in messages[:midpoint])
    second_half = " ".join(m.lower() for m in messages[midpoint:])

    trust_in_first = any(
        w in first_half
        for w in (ROMANCE_TRUST_WORDS + AUTHORITY_IMPERSONATION_WORDS + INVESTMENT_WORDS)
    )
    payment_in_second = any(w in second_half for w in PAYMENT_REQUEST_WORDS)

    return trust_in_first and payment_in_second


def parse_conversation(raw_text: str) -> list:
    """
    Parse a pasted conversation into an ordered list of message strings.
    Accepts lines like "Name: message text" (sender label stripped) or
    plain unlabeled lines (one message per line).
    """
    messages = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        match = re.match(r"^[A-Za-z0-9 _.'-]{1,30}:\s*(.+)$", line)
        messages.append(match.group(1) if match else line)
    return messages
