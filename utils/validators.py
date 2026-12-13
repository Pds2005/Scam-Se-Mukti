"""
Input validation & sanitization helpers shared across detectors and routes.
"""

import re


_URL_REGEX = re.compile(
    r"^https?://"
    r"(?:[^\s/@:?#]+(?::[^\s/@]*)?@)?"                       # optional user:pass@
    r"(?:"
    r"(?:\d{1,3}\.){3}\d{1,3}"                              # IPv4
    r"|\[[0-9a-fA-F:.]+\]"                                  # IPv6
    r"|(?:[a-zA-Z0-9](?:[a-zA-Z0-9_-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,63}"  # domain
    r"|localhost"
    r")"
    r"(?::\d{1,5})?"
    r"(?:[/?#]\S*)?$"
)

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def is_valid_url(value: str) -> bool:
    """Return True if `value` is a syntactically valid URL."""
    if not value or not isinstance(value, str):
        return False
    value = value.strip()
    candidate = value if re.match(r"^https?://", value, re.I) else f"http://{value}"
    if re.search(r"\s", candidate) or len(candidate) > 2048:
        return False
    return bool(_URL_REGEX.match(candidate))


def is_valid_email(value: str) -> bool:
    """Return True if `value` looks like a valid email address."""
    if not value or not isinstance(value, str):
        return False
    return bool(EMAIL_REGEX.match(value.strip()))


def normalize_url(value: str) -> str:
    """Ensure a URL has a scheme; strip whitespace."""
    value = value.strip()
    if not re.match(r"^https?://", value, re.I):
        value = f"http://{value}"
    return value


def sanitize_text(value: str, max_length: int = 20000) -> str:
    """Basic sanitization for free-text input (messages / email bodies)."""
    if not value:
        return ""
    value = value.strip()
    value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", value)
    return value[:max_length]


def is_non_empty(value: str) -> bool:
    return bool(value and value.strip())
