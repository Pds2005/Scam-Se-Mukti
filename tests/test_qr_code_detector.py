"""
Tests for detectors/qr_code_detector.py

Generates real QR code images on the fly (via OpenCV's QRCodeEncoder, so
no extra test-only dependency is required beyond opencv-python) and feeds
the encoded PNG bytes through the detector exactly as an uploaded file
would arrive.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pytest

cv2 = pytest.importorskip("cv2")
import numpy as np

from detectors.qr_code_detector import QRCodeDetector


def make_qr_png_bytes(text: str) -> bytes:
    encoder = cv2.QRCodeEncoder.create()
    img = encoder.encode(text)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


@pytest.fixture
def detector():
    return QRCodeDetector()


def test_no_image_data_returns_error(detector):
    result = detector.analyze(b"")
    assert result["valid"] is False


def test_non_image_bytes_returns_error(detector):
    result = detector.analyze(b"this is not an image")
    assert result["valid"] is False


def test_image_with_no_qr_code_returns_error(detector):
    blank = np.ones((200, 200, 3), dtype=np.uint8) * 255
    ok, buf = cv2.imencode(".png", blank)
    result = detector.analyze(buf.tobytes())
    assert result["valid"] is False
    assert "No QR code" in result["error"]


def test_legitimate_url_scores_low(detector):
    img_bytes = make_qr_png_bytes("https://www.wikipedia.org")
    result = detector.analyze(img_bytes)
    assert result["valid"] is True
    assert result["payloads"][0]["payload_type"] == "url"
    assert result["verdict"] == "safe"


def test_phishing_style_url_flagged(detector):
    img_bytes = make_qr_png_bytes("http://192.168.1.1/login-verify-account")
    result = detector.analyze(img_bytes)
    assert result["valid"] is True
    assert result["verdict"] in ("suspicious", "dangerous")
    assert any("IP address" in s for s in result["payloads"][0]["triggered_signals"])


def test_crypto_address_flagged(detector):
    img_bytes = make_qr_png_bytes("bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq")
    result = detector.analyze(img_bytes)
    assert result["valid"] is True
    assert result["payloads"][0]["payload_type"] == "crypto_address"
    assert result["verdict"] != "safe"


def test_plain_text_low_risk(detector):
    img_bytes = make_qr_png_bytes("Just some plain text")
    result = detector.analyze(img_bytes)
    assert result["valid"] is True
    assert result["payloads"][0]["payload_type"] == "text"
    assert result["verdict"] == "safe"


def test_upi_payment_qr_is_classified_not_plain_text(detector):
    result = detector.analyze(make_qr_png_bytes("upi://pay?pa=shop@okicici&pn=Chai%20Wala"))
    assert result["valid"] is True
    assert result["payloads"][0]["payload_type"] == "upi"
    assert result["payloads"][0]["upi"]["vpa"] == "shop@okicici"


def test_upi_collect_request_is_dangerous(detector):
    result = detector.analyze(make_qr_png_bytes("upi://collect?pa=x@paytm&pn=Rahul&am=9999"))
    assert result["verdict"] == "dangerous"


def test_upi_refund_cashback_scam_is_flagged(detector):
    result = detector.analyze(
        make_qr_png_bytes("upi://pay?pa=refund.support@ybl&pn=Cashback%20Reward&am=5000"))
    assert result["verdict"] in ("suspicious", "dangerous")


def test_well_known_site_not_flagged_even_with_path(detector):
    result = detector.analyze(make_qr_png_bytes("https://github.com/torvalds/linux"))
    assert result["verdict"] == "safe"


def test_lookalike_domain_not_trusted(detector):
    result = detector.analyze(make_qr_png_bytes("https://paypal.com.secure-login.xyz/a"))
    assert result["verdict"] == "dangerous"


def test_javascript_scheme_is_dangerous(detector):
    result = detector.analyze(make_qr_png_bytes("javascript:alert(1)"))
    assert result["verdict"] == "dangerous"


def test_plain_http_url_is_never_safe(detector):
    result = detector.analyze(make_qr_png_bytes("http://myshop.in/menu"))
    assert result["verdict"] != "safe"


def test_http_with_phishing_wording_is_dangerous(detector):
    result = detector.analyze(make_qr_png_bytes("http://sbi-update.in/login"))
    assert result["verdict"] == "dangerous"


def test_https_site_still_safe(detector):
    result = detector.analyze(make_qr_png_bytes("https://www.wikipedia.org"))
    assert result["verdict"] == "safe"


def test_link_embedded_in_text_is_not_safe(detector):
    payload = "416254 http://patelmunaf.com/adobe/adobe/ Name: url, dtype: object"
    result = detector.analyze(make_qr_png_bytes(payload))
    assert result["payloads"][0]["payload_type"] == "url"
    assert result["verdict"] != "safe"


def test_embedded_https_site_in_text_stays_safe(detector):
    result = detector.analyze(make_qr_png_bytes("Visit https://www.wikipedia.org today"))
    assert result["payloads"][0]["payload_type"] == "url"
    assert result["verdict"] == "safe"


def test_plain_text_without_link_still_safe(detector):
    result = detector.analyze(make_qr_png_bytes("Meeting at 5pm, room 204"))
    assert result["verdict"] == "safe"
