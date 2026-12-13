"""
Tests for detectors/password_checker.py
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pytest

from detectors.password_checker import PasswordChecker


@pytest.fixture
def checker():
    return PasswordChecker()


def test_empty_password_returns_error(checker):
    result = checker.analyze("")
    assert result["valid"] is False


def test_common_password_flagged(checker):
    result = checker.analyze("password")
    assert result["is_common_password"] is True
    assert result["strength"] == "very weak"


def test_short_password_flagged(checker):
    result = checker.analyze("Ab1!")
    assert any("8 characters" in issue for issue in result["issues"])


def test_strong_password_scores_well(checker):
    result = checker.analyze("Xk9$mQp2!vLr7@Nz")
    assert result["score"] >= 70
    assert result["strength"] in ("strong", "very strong")


def test_missing_character_classes_flagged(checker):
    result = checker.analyze("alllowercaseletters")
    assert not result["composition"]["has_uppercase"]
    assert not result["composition"]["has_digit"]
    assert not result["composition"]["has_symbol"]
    assert len(result["issues"]) >= 3


def test_repeated_characters_flagged(checker):
    result = checker.analyze("Aaaa1111!!!!")
    assert any("repeated characters" in issue for issue in result["issues"])


def test_sequential_pattern_flagged(checker):
    result = checker.analyze("MyPass1234abcd!")
    assert any("sequence" in issue for issue in result["issues"])
