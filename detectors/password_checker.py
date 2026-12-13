"""
PasswordChecker: rule-based password strength analysis.
"""

import math
import re
from pathlib import Path

COMMON_PASSWORDS_PATH = Path(__file__).resolve().parent.parent / "datasets" / "common_passwords.txt"

_BUILTIN_COMMON_PASSWORDS = {
    "123456", "password", "123456789", "12345678", "12345", "qwerty",
    "abc123", "111111", "123123", "letmein", "welcome", "admin",
    "iloveyou", "monkey", "football", "password1", "1234567", "qwerty123",
    "dragon", "master", "login", "princess", "sunshine", "passw0rd",
}

# Very common base words people decorate with digits/symbols/years ("Password@123", "Summer2024!").
_COMMON_BASES = {
    "password", "passw0rd", "pass", "passwd", "admin", "administrator", "root", "login", "welcome", "letmein", "qwerty", "qwertyuiop",
    "asdfgh", "asdfghjkl", "zxcvbnm", "iloveyou", "iloveu", "monkey", "dragon", "master", "football", "cricket", "baseball", "soccer",
    "sunshine", "princess", "superman", "batman", "shadow", "michael", "jennifer", "hello", "freedom", "whatever", "trustno",
    "india", "indian", "bharat", "delhi", "mumbai", "pune", "ganesh", "krishna", "shiva", "sairam", "jaishreeram", "ramram",
    "summer", "winter", "spring", "autumn", "monsoon", "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "monday", "sunday", "test", "testing", "guest", "user", "demo", "default",
    "secret", "changeme", "newpass", "mypassword", "abc", "abcd", "abcde", "abcdef", "love", "lover", "angel", "family", "friends",
    "google", "facebook", "amazon", "flipkart", "company", "office", "work", "home", "house", "computer", "internet", "banking",
}
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b", "@": "a", "$": "s", "!": "i"})

SEQUENTIAL_PATTERNS = ["0123456789", "abcdefghijklmnopqrstuvwxyz", "qwertyuiop", "asdfghjkl", "zxcvbnm"]


class PasswordChecker:
    def __init__(self):
        self.common_passwords = self._load_common_passwords()

    def _load_common_passwords(self) -> set:
        if COMMON_PASSWORDS_PATH.exists():
            with open(COMMON_PASSWORDS_PATH, "r", encoding="utf-8", errors="ignore") as f:
                return {line.strip().lower() for line in f if line.strip()}
        return _BUILTIN_COMMON_PASSWORDS

    @staticmethod
    def _common_base(password: str):
        """If the password is just a common word plus digits/symbols/year (optionally leet-speak), return that word."""
        lowered = password.lower()
        candidates = {lowered, lowered.translate(_LEET)}
        for cand in candidates:
            core = re.sub(r"[^a-z]", "", cand)       # keep letters only (drops digits, symbols, years)
            if core in _COMMON_BASES:
                return core
        return None

    def analyze(self, password: str) -> dict:
        if not password:
            return {"valid": False, "error": "Password is empty."}

        issues = []
        length = len(password)

        has_lower = bool(re.search(r"[a-z]", password))
        has_upper = bool(re.search(r"[A-Z]", password))
        has_digit = bool(re.search(r"\d", password))
        has_symbol = bool(re.search(r"[^a-zA-Z0-9]", password))

        charset_size = (
            (26 if has_lower else 0)
            + (26 if has_upper else 0)
            + (10 if has_digit else 0)
            + (32 if has_symbol else 0)
        )
        entropy_bits = round(length * math.log2(max(charset_size, 1)), 2)

        if length < 8:
            issues.append("Shorter than the recommended minimum of 8 characters")
        if not has_lower:
            issues.append("Missing lowercase letters")
        if not has_upper:
            issues.append("Missing uppercase letters")
        if not has_digit:
            issues.append("Missing digits")
        if not has_symbol:
            issues.append("Missing special characters (e.g. !@#$%)")

        is_common = password.lower() in self.common_passwords
        if is_common:
            issues.append("Found in common password lists — trivially guessable")

        common_base = None if is_common else self._common_base(password)
        if common_base:
            issues.append(f"Built on the very common word '{common_base}' with predictable additions "
                          "(digits, symbols or a year) — attackers try these first")

        has_repeats = bool(re.search(r"(.)\1{2,}", password))
        if has_repeats:
            issues.append("Contains 3+ repeated characters in a row")

        has_sequence = any(
            seq_part in password.lower()
            for pattern in SEQUENTIAL_PATTERNS
            for seq_part in [pattern[i:i + 4] for i in range(len(pattern) - 3)]
        )
        if has_sequence:
            issues.append("Contains a keyboard/alphabetic/numeric sequence (e.g. 'abcd', '1234')")

        score = self._score(entropy_bits, is_common, has_repeats, has_sequence, length, bool(common_base))

        return {
            "valid": True,
            "length": length,
            "entropy_bits": entropy_bits,
            "strength": self._strength_label(score),
            "score": score,
            "is_common_password": is_common,
            "composition": {
                "has_lowercase": has_lower,
                "has_uppercase": has_upper,
                "has_digit": has_digit,
                "has_symbol": has_symbol,
            },
            "issues": issues,
        }

    @staticmethod
    def _score(entropy_bits, is_common, has_repeats, has_sequence, length, common_base=False) -> int:
        if is_common:
            return 2
        score = min(int(entropy_bits / 1.2), 100)
        if common_base:
            score = min(score, 20)
        if length < 8:
            score = min(score, 30)
        if has_repeats:
            score -= 10
        if has_sequence:
            score -= 10
        return max(0, min(score, 100))

    @staticmethod
    def _strength_label(score: int) -> str:
        if score < 30:
            return "very weak"
        if score < 50:
            return "weak"
        if score < 70:
            return "moderate"
        if score < 90:
            return "strong"
        return "very strong"


password_checker = PasswordChecker()
