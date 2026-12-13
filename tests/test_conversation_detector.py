"""
Tests for detectors/conversation_detector.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pytest

from detectors.conversation_detector import ConversationDetector


@pytest.fixture
def detector():
    return ConversationDetector()


def test_empty_conversation_returns_error(detector):
    result = detector.analyze(raw_text="")
    assert result["valid"] is False


def test_benign_conversation_low_risk(detector):
    convo = (
        "Them: Hey, are we still meeting for coffee tomorrow?\n"
        "Me: Yes! 10am works for me.\n"
        "Them: Great, see you then!"
    )
    result = detector.analyze(raw_text=convo)
    assert result["valid"] is True
    assert result["risk_score"] < 30
    assert result["verdict"] == "safe"


def test_romance_scam_pattern_detected(detector):
    convo = (
        "Them: I've never felt this way about anyone, you're my soulmate.\n"
        "Them: I'm deployed overseas right now, that's why my camera doesn't work.\n"
        "Them: Please don't tell your family about us yet, it's our secret.\n"
        "Them: I'm stuck at customs and need you to wire transfer $800 for my equipment."
    )
    result = detector.analyze(raw_text=convo)
    assert result["valid"] is True
    assert result["verdict"] in ("suspicious", "dangerous")
    assert result["scam_type"] == "romance"
    assert result["escalation_pattern_detected"] is True
    assert len(result["flagged_messages"]) > 0


def test_investment_scam_pattern_detected(detector):
    convo = (
        "Them: I run an exclusive investment opportunity with guaranteed returns.\n"
        "Them: Our crypto trading platform can double your money in a week.\n"
        "Them: Just send your initial deposit to get started, limited spots available."
    )
    result = detector.analyze(raw_text=convo)
    assert result["scam_type"] == "investment"
    assert result["verdict"] in ("suspicious", "dangerous")


def test_accepts_pre_split_message_list(detector):
    messages = ["Hi there", "How are you doing today?"]
    result = detector.analyze(messages=messages)
    assert result["valid"] is True
    assert result["message_count"] == 2


def test_embedded_urls_extracted(detector):
    convo = "Them: Click here to verify your account http://192.168.1.1/verify"
    result = detector.analyze(raw_text=convo)
    assert len(result["embedded_urls"]) == 1
