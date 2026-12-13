"""
Tests for detectors/message_detector.py
Runs against the heuristic fallback by default (no trained model required).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pytest

from detectors.message_detector import MessageDetector


@pytest.fixture
def detector():
    return MessageDetector()


def test_empty_message_returns_error(detector):
    result = detector.analyze("")
    assert result["valid"] is False


def test_benign_message_low_risk(detector):
    result = detector.analyze("Hey, are we still on for lunch tomorrow?")
    assert result["valid"] is True
    assert result["risk_score"] < 50


def test_scam_message_flagged(detector):
    text = (
        "URGENT! Your account has been suspended. Click here immediately to "
        "verify your account and claim your prize: http://bit.ly/verify-now"
    )
    result = detector.analyze(text)
    assert result["valid"] is True
    assert result["risk_score"] > 40
    assert result["verdict"] in ("suspicious", "dangerous")


def test_embedded_url_is_cross_checked(detector):
    text = "Please verify at http://192.168.0.5/login immediately!"
    result = detector.analyze(text)
    assert len(result["embedded_url_findings"]) == 1
    assert result["embedded_url_findings"][0]["valid"] is True


def test_triggered_signals_present_for_scam(detector):
    text = "WINNER! You won a free gift card, claim now!!! Send your password."
    result = detector.analyze(text)
    assert len(result["triggered_signals"]) > 0
