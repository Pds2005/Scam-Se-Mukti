"""
Feature extraction for phishing-URL detection.

These functions are used BOTH at training time (ml/train_url_model.py,
via ml/feature_engineering.py) and at inference time
(detectors/url_detector.py) so the feature vector layout must stay in sync.
"""

import re
import math
from urllib.parse import urlparse

from utils.domain import extract as _extract_domain

SUSPICIOUS_WORDS = [
    "login", "verify", "update", "secure", "account", "banking", "confirm",
    "signin", "webscr", "password", "suspend", "urgent", "click", "free",
    "bonus", "gift", "invoice", "alert", "unlock", "limited",
]

SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
    "buff.ly", "adf.ly", "shorte.st", "cutt.ly",
}

SUSPICIOUS_TLDS = {
    "xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "online", "site", "icu", "buzz", "live",
    "work", "club", "vip", "pw", "link", "support", "cloud", "cc", "monster", "rest", "fit",
}

# Brands that phishers love to impersonate. If one of these shows up in the subdomain/path but
# the actual registered domain isn't that brand, it's a classic impersonation pattern.
BRAND_TOKENS = [
    "paypal", "sbi", "hdfc", "icici", "axis", "kotak", "amazon", "netflix", "apple", "microsoft", "google",
    "paytm", "phonepe", "irctc", "aadhaar", "uidai", "incometax", "flipkart", "facebook", "instagram",
    "whatsapp", "airtel", "jio", "dhl", "fedex", "gpay",
]

FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_slashes",
    "num_digits",
    "num_special_chars",
    "num_subdomains",
    "has_ip_address",
    "has_at_symbol",
    "has_https",
    "has_port",
    "is_shortened",
    "suspicious_word_count",
    "domain_length",
    "path_length",
    "query_length",
    "entropy",
    "digit_letter_ratio",
    "suspicious_tld",
    "brand_impersonation",
    "hostname_hyphens",
    "keywords_in_hostname",
    "path_depth",
]


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    probs = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)


def _has_ip_address(hostname: str) -> bool:
    pattern = re.compile(
        r"^(\d{1,3}\.){3}\d{1,3}$|^0x[0-9a-fA-F]+$"
    )
    return bool(pattern.match(hostname or ""))


def extract_url_features(url: str) -> dict:
    """Return an ordered dict of numeric features for a single URL."""
    if not url:
        url = ""

    parsed = urlparse(url if "://" in url else f"http://{url}")
    hostname = parsed.hostname or ""
    ext = _extract_domain(url)
    registered_domain = ".".join(part for part in [ext.domain, ext.suffix] if part)

    sub_and_path = f"{ext.subdomain}.{(parsed.path or '').lower()}".lower()
    brand_hit = any(b in sub_and_path for b in BRAND_TOKENS) or any(
        b in ext.domain and ext.domain != b for b in BRAND_TOKENS if len(b) >= 4 and ext.domain != b
    )
    features = {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_slashes": url.count("/"),
        "num_digits": sum(c.isdigit() for c in url),
        "num_special_chars": len(re.findall(r"[^a-zA-Z0-9./:_-]", url)),
        "num_subdomains": max(len(ext.subdomain.split(".")), 0) if ext.subdomain else 0,
        "has_ip_address": int(_has_ip_address(hostname)),
        "has_at_symbol": int("@" in url),
        "has_https": int(parsed.scheme == "https"),
        "has_port": int(parsed.port is not None) if hostname else 0,
        "is_shortened": int(registered_domain in SHORTENER_DOMAINS),
        "suspicious_word_count": sum(
            1 for w in SUSPICIOUS_WORDS if w in url.lower()
        ),
        "domain_length": len(registered_domain),
        "path_length": len(parsed.path or ""),
        "query_length": len(parsed.query or ""),
        "entropy": round(_shannon_entropy(url), 4),
        "digit_letter_ratio": round(
            sum(c.isdigit() for c in url) / max(sum(c.isalpha() for c in url), 1), 4
        ),
        "suspicious_tld": int(ext.suffix.split(".")[-1] in SUSPICIOUS_TLDS),
        "brand_impersonation": int(brand_hit),
        "hostname_hyphens": hostname.count("-"),
        "keywords_in_hostname": sum(1 for w in SUSPICIOUS_WORDS if w in hostname.lower()),
        "path_depth": len([p for p in (parsed.path or "").split("/") if p]),
    }
    return features


def features_to_vector(features: dict) -> list:
    """Convert a feature dict into an ordered list matching FEATURE_NAMES."""
    return [features[name] for name in FEATURE_NAMES]


def extract_url_feature_vector(url: str) -> list:
    return features_to_vector(extract_url_features(url))
