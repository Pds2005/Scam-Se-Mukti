"""
Tests for detectors/url_detector.py
Runs against the heuristic fallback by default (no trained model required).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pytest

from detectors.url_detector import URLDetector


@pytest.fixture
def detector():
    return URLDetector()


def test_invalid_url_returns_error(detector):
    result = detector.analyze("not a url at all")
    assert result["valid"] is False
    assert "error" in result


def test_valid_https_url_is_analyzed(detector):
    result = detector.analyze("https://www.example.com")
    assert result["valid"] is True
    assert 0 <= result["risk_score"] <= 100
    assert result["verdict"] in ("safe", "suspicious", "dangerous")


def test_ip_address_url_flagged_as_risky(detector):
    result = detector.analyze("http://192.168.1.1/login")
    assert result["valid"] is True
    assert result["risk_score"] > 0
    assert any("IP address" in s for s in result["triggered_signals"])


def test_at_symbol_url_flagged(detector):
    result = detector.analyze("http://trusted-bank.com@malicious.example/login")
    assert any("@" in s for s in result["triggered_signals"])


def test_shortened_url_flagged(detector):
    result = detector.analyze("http://bit.ly/abc123")
    assert result["features"]["is_shortened"] == 1


def test_suspicious_keywords_increase_score(detector):
    safe = detector.analyze("https://www.example.com/about")
    risky = detector.analyze("http://verify-login-secure-account.example-update.com")
    assert risky["risk_score"] >= safe["risk_score"]
