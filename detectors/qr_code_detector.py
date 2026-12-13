"""
QRCodeDetector: decodes QR code(s) from an uploaded image and analyzes
the payload for phishing/scam indicators ("quishing" attacks).

QR codes are a distinct risk from a typed/clicked link: the destination
is completely opaque until after you've scanned it, so the usual
"hover to preview" instinct doesn't apply — making shorteners and
lookalike domains especially effective here, and a bare crypto wallet
address (common in fake parking-meter / fake-refund / fake-charity QR
stickers) means there's no URL to even evaluate.

Decoding uses OpenCV's built-in QRCodeDetector via utils/qr_utils.py
(shared with ml/train_qr_url_model.py so training and inference decode
identically). URL payloads are scored with models/qr_url_model.pkl if
it's been trained (see ml/train_qr_url_model.py — trained specifically
on URLs recovered from the samahsadiq/benign-and-malicious-qr-codes
dataset), falling back to the general-purpose url_detector otherwise.
"""

import re
import sys
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd

try:
    import joblib
except ImportError:
    joblib = None

from config import config
from utils.qr_utils import available as qr_decoding_available, decode_qr_from_bytes
from utils.url_features import extract_url_features, FEATURE_NAMES
from utils.validators import normalize_url
from utils.domain import extract as extract_domain
from detectors.url_detector import url_detector, URLDetector

BITCOIN_ADDRESS_REGEX = re.compile(r"^(bc1[a-z0-9]{25,59}|[13][a-km-zA-HJ-NP-Z1-9]{25,34})$")
ETH_ADDRESS_REGEX = re.compile(r"^0x[a-fA-F0-9]{40}$")
URL_PREFIX_REGEX = re.compile(r"^(https?://|www\.)", re.IGNORECASE)

# Well-known sites. Only an EXACT registered-domain match counts (paypal.com.evil.xyz has
# the registered domain evil.xyz, so it never matches), and only when the URL has no '@'
# trick and no raw IP. The ML models are trained on a small corpus and can over-flag
# perfectly normal sites, so a match caps the score instead of trusting the model blindly.
TRUSTED_DOMAINS = {
    "google.com", "youtube.com", "wikipedia.org", "github.com", "microsoft.com", "apple.com",
    "amazon.com", "amazon.in", "flipkart.com", "linkedin.com", "facebook.com", "instagram.com",
    "whatsapp.com", "twitter.com", "x.com", "paytm.com", "phonepe.com", "irctc.co.in",
    "npci.org.in", "uidai.gov.in", "incometax.gov.in", "sbi.co.in", "hdfcbank.com",
    "icicibank.com", "axisbank.com", "kotak.com", "gov.in", "nic.in", "swiggy.com",
    "zomato.com", "myntra.com", "adobe.com", "dropbox.com", "zoom.us", "outlook.com",
    "office.com", "live.com", "stackoverflow.com", "mozilla.org", "python.org",
}
TRUSTED_CAP = 15

# Extra brands commonly impersonated in QR/PDF phishing ("/adobe/adobe/", "/dropbox/doc").
# Kept here (not in url_features) so the trained models' feature definitions stay unchanged.
EXTRA_BRANDS = (
    "adobe", "dropbox", "docusign", "onedrive", "sharepoint", "office365", "outlook", "zoom",
    "linkedin", "telegram", "binance", "coinbase", "metamask", "usps", "indiapost", "pnb",
    "bankofbaroda", "canarabank", "meesho", "ola", "uber", "swiggy", "zomato", "hotstar",
    "disney", "spotify", "steam", "epicgames",
)

# Links / UPI strings hidden INSIDE other text, e.g. "416254 http://x.com/adobe Name: url".
# A QR payload that merely contains a link is still a link: a phone's scanner or the person
# reading it will follow it, so it must be scored exactly like a bare URL.
EMBEDDED_URL_REGEX = re.compile(r"(?:https?://|www\.)[^\s<>\"'\])]+", re.IGNORECASE)
EMBEDDED_UPI_REGEX = re.compile(r"upi://[^\s<>\"']+", re.IGNORECASE)

# Free hosting / page-builder domains: anyone can publish here, so a login/verify-style page on
# one is a classic phishing host even though the parent domain itself is reputable.
FREE_HOSTING = ("github.io", "pages.dev", "web.app", "firebaseapp.com", "netlify.app",
                "vercel.app", "weebly.com", "wixsite.com", "blogspot.com", "000webhostapp.com",
                "glitch.me", "herokuapp.com", "workers.dev", "repl.co")

UPI_SCAM_WORDS = (
    "kyc", "refund", "cashback", "reward", "lottery", "prize", "claim", "helpdesk",
    "customercare", "support", "winner", "bonus", "offer", "receive",
)


class QRCodeDetector:
    def __init__(self):
        self.available = qr_decoding_available()
        self.qr_url_model = None
        self._load_qr_url_model()

    def _load_qr_url_model(self):
        if joblib is not None and config.QR_URL_MODEL_PATH.exists():
            try:
                self.qr_url_model = joblib.load(config.QR_URL_MODEL_PATH)
            except Exception as exc:
                print(f"[QRCodeDetector] Failed to load QR-specific URL model: {exc}")
                self.qr_url_model = None

    @property
    def using_qr_specific_model(self) -> bool:
        return self.qr_url_model is not None

    def analyze(self, image_bytes: bytes, deep: bool = False) -> dict:
        if not self.available:
            return {
                "valid": False,
                "error": "QR decoding is unavailable: opencv-python is not installed.",
            }

        if not image_bytes:
            return {"valid": False, "error": "No image data provided."}

        payloads = decode_qr_from_bytes(image_bytes)
        if not payloads:
            return {"valid": False, "error": "No QR code was found in this image."}

        analyzed = [self._analyze_payload(p, deep=deep) for p in payloads]
        overall_risk = max((p["risk_score"] for p in analyzed), default=0)

        return {
            "valid": True,
            "qr_code_count": len(payloads),
            "risk_score": overall_risk,
            "verdict": self._verdict(overall_risk),
            "payloads": analyzed,
        }

    def _score_url_payload(self, payload: str) -> dict:
        """
        Score a URL recovered from a QR code.

        The QR-specific model alone was overconfident on ordinary sites (it is trained on a
        small QR corpus), so the score is now a blend of:
          - the QR-specific model (when trained), and
          - the general URL detector (model or heuristic fallback),
        plus two guard rails:
          - strong structural red flags (raw IP, '@' trick, shortener, brand impersonation)
            can never end up below "suspicious", and
          - exact matches on well-known domains are capped low.
        """
        url = normalize_url(payload)
        features = extract_url_features(url)
        signals = URLDetector._triggered_signals(features)

        general = url_detector.analyze(url)
        general_score = general.get("risk_score") if general.get("valid") else None

        qr_score = None
        if self.qr_url_model is not None:
            vector = pd.DataFrame([features], columns=FEATURE_NAMES)
            qr_score = round(float(self.qr_url_model.predict_proba(vector)[0][1]) * 100, 2)

        parts = [x for x in (qr_score, general_score) if x is not None]
        score = sum(parts) / len(parts) if parts else 50.0
        if qr_score is not None and general_score is not None:
            source = "qr_model_blended_with_url_model"
        elif qr_score is not None:
            source = "qr_specific_ml_model"
        else:
            source = general.get("confidence_source", "heuristic_fallback")

        strong = (features["has_ip_address"] or features["has_at_symbol"]
                  or features["is_shortened"] or features["brand_impersonation"])
        if strong:
            score = max(score, 60.0)
            if features["suspicious_tld"] or not features["has_https"]:
                score = max(score, 70.0)

        # A QR code is scanned blind, so an unencrypted http:// link is never "safe", and
        # http + phishing-style wording is a strong signal even when no ML model is trained
        # (the heuristic fallback alone rates these as low as 10/100).
        if not features["has_https"]:
            score = max(score, 40.0)
            words = features["suspicious_word_count"]
            if words >= 2 or (words >= 1 and features["num_hyphens"] >= 1):
                score = max(score, 70.0)
            elif words >= 1:
                score = max(score, 55.0)

        reg = extract_domain(url)
        host_l = (urlparse(url).hostname or "").lower()
        sub_path = f"{reg.subdomain}.{(urlparse(url).path or '').lower()}"
        extra = [b for b in EXTRA_BRANDS if b in sub_path and reg.domain != b]
        if extra and not features["brand_impersonation"]:
            score = max(score, 60.0)
            signals.append(
                f"Mentions the brand '{extra[0]}' but the real domain is {host_l} — "
                "a classic impersonation pattern"
            )

        host = (urlparse(url).hostname or "").lower()
        if host.endswith(FREE_HOSTING) and (features["suspicious_word_count"] or features["brand_impersonation"]):
            score = max(score, 55.0)
            signals.append("Hosted on a free page-hosting service with login/verify-style wording")

        registered = extract_domain(url)
        reg_domain = ".".join(x for x in (registered.domain, registered.suffix) if x)
        trusted = (reg_domain in TRUSTED_DOMAINS or registered.suffix in TRUSTED_DOMAINS) and not (
            features["has_at_symbol"] or features["has_ip_address"])
        if trusted:
            score = min(score, TRUSTED_CAP) if features["has_https"] else min(score, 40.0)
            signals = [x for x in signals if "Mentions a well-known brand" not in x]
            signals.append(f"Domain {reg_domain} belongs to a well-known site")

        return {
            "risk_score": round(score, 2),
            "triggered_signals": signals,
            "confidence_source": source,
            "url_analysis": general,
        }

    def _analyze_upi(self, payload: str) -> dict:
        """
        UPI payment QR (upi://pay?pa=...&pn=...&am=...). In India this is the main QR scam
        vector: fraudsters send a "payment" QR and say it is to RECEIVE money. A UPI QR
        only ever sends money out of your account.
        """
        parsed = urlparse(payload.strip())
        qs = {k.lower(): unquote(v[0]) for k, v in parse_qs(parsed.query).items() if v}
        action = (parsed.netloc or parsed.path).strip("/").lower()
        vpa = qs.get("pa", "")
        name = qs.get("pn", "")
        note = qs.get("tn", "")
        amount = qs.get("am", "")

        score = 20.0
        signals = [
            "This is a UPI PAYMENT QR: scanning it sends money OUT of your account. "
            "You never need to scan a QR or enter your UPI PIN to RECEIVE money."
        ]
        if vpa:
            signals.append(f"Pays to UPI ID: {vpa}" + (f" ({name})" if name else ""))
        else:
            score += 40
            signals.append("No payee UPI ID (pa) found — malformed or tampered payment QR")
        if action == "collect":
            score += 50
            signals.append("This is a money COLLECT request, not a normal shop payment QR")
        if amount:
            try:
                amt = float(amount)
            except ValueError:
                amt = None
            score += 10
            if amt is not None and amt >= 10000:
                score += 10
            signals.append(
                f"Amount is pre-filled ({amount}) — check it matches exactly what you owe"
            )
        haystack = f"{vpa} {name} {note}".lower()
        hits = [w for w in UPI_SCAM_WORDS if w in haystack]
        if hits:
            score += 45
            signals.append(
                "Payee/note contains scam-style words (" + ", ".join(hits[:4]) + ") — "
                "refund/cashback/KYC/reward QR codes are a common fraud pattern"
            )
        return {"risk_score": min(score, 100.0), "triggered_signals": signals,
                "upi": {"vpa": vpa, "name": name, "amount": amount, "action": action}}

    def _analyze_payload(self, payload: str, deep: bool = False) -> dict:
        raw_payload = payload
        payload_type = self._classify_payload(payload)
        embedded = False

        if payload_type == "text":
            upi_hit = EMBEDDED_UPI_REGEX.search(payload)
            urls = [u.rstrip(".,;:!?") for u in EMBEDDED_URL_REGEX.findall(payload)]
            if upi_hit:
                payload, payload_type, embedded = upi_hit.group(0), "upi", True
            elif urls:
                # score each embedded link, keep the riskiest
                payload = max(urls, key=lambda u: self._score_url_payload(u)["risk_score"])
                payload_type, embedded = "url", True

        entry = {
            "raw_content": raw_payload,
            "payload_type": payload_type,
            "triggered_signals": [],
        }
        if embedded:
            entry["extracted_target"] = payload
            entry["triggered_signals"].append(
                "A link is hidden inside other text in this QR code — "
                f"extracted and checked: {payload}"
            )

        if payload_type == "url":
            scored = self._score_url_payload(payload)
            entry["risk_score"] = scored["risk_score"]
            entry["confidence_source"] = scored["confidence_source"]
            entry["triggered_signals"] = entry["triggered_signals"] + scored["triggered_signals"]
            if "url_analysis" in scored:
                entry["url_analysis"] = scored["url_analysis"]
            entry["triggered_signals"].append(
                "This is a URL inside a QR code — you can't preview the real destination "
                "before scanning, unlike hovering over a typed link"
            )
            if deep:
                from detectors.website_checker import website_checker
                entry["website_analysis"] = website_checker.analyze(payload)
                entry["risk_score"] = max(entry["risk_score"], entry["website_analysis"].get("risk_score", 0))

        elif payload_type == "upi":
            scored = self._analyze_upi(payload)
            entry["risk_score"] = scored["risk_score"]
            entry["triggered_signals"] = entry["triggered_signals"] + scored["triggered_signals"]
            entry["upi"] = scored["upi"]

        elif payload_type == "dangerous_scheme":
            entry["risk_score"] = 85
            entry["triggered_signals"] = [
                "QR contains executable-style content (javascript:/data: scheme) "
                "instead of a normal link — do not open it"
            ]

        elif payload_type == "crypto_address":
            entry["risk_score"] = 65
            entry["triggered_signals"] = [
                "Contains a cryptocurrency wallet address with no surrounding context",
                "Unsolicited crypto-payment QR codes are a common scam pattern "
                "(fake parking meters, fake refunds, fake charity donation stickers) "
                "— verify the recipient through an official channel before paying",
            ]

        elif payload_type == "wifi":
            entry["risk_score"] = 20
            entry["triggered_signals"] = [
                "Connects to a WiFi network automatically — only use this if you trust "
                "whoever placed this code (rogue access points can intercept traffic)",
            ]

        else:
            entry["risk_score"] = 10
            entry["triggered_signals"] = [
                "Plain text/other content — no link or payment request detected",
            ]

        entry["verdict"] = self._verdict(entry["risk_score"])
        return entry

    @staticmethod
    def _classify_payload(payload: str) -> str:
        stripped = payload.strip()
        if URL_PREFIX_REGEX.match(stripped):
            return "url"
        low = stripped.lower()
        if low.startswith("upi:"):
            return "upi"
        if low.startswith(("javascript:", "data:", "vbscript:")):
            return "dangerous_scheme"
        if BITCOIN_ADDRESS_REGEX.match(stripped) or ETH_ADDRESS_REGEX.match(stripped):
            return "crypto_address"
        if stripped.upper().startswith("WIFI:"):
            return "wifi"
        if stripped.upper().startswith("BEGIN:VCARD"):
            return "vcard"
        if stripped.lower().startswith("mailto:"):
            return "email"
        if stripped.lower().startswith("tel:"):
            return "phone"
        return "text"

    @staticmethod
    def _verdict(risk_score: float) -> str:
        if risk_score <= config.RISK_LOW_MAX:
            return "safe"
        if risk_score <= config.RISK_MEDIUM_MAX:
            return "suspicious"
        return "dangerous"


qr_code_detector = QRCodeDetector()
