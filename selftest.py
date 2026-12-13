#!/usr/bin/env python
"""
End-to-end self-test. No pytest needed:   python run.py test   (or: python selftest.py)

Checks: trained models are loaded, detectors give sensible verdicts on a hand-written
probe set (independent of the training data), QR decoding works, every page/API route
responds, scan history is saved in SQLite, and the SSRF guard blocks internal addresses.
"""

import os
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Use a throw-away database so testing never touches your real scan history.
_tmp = tempfile.mkdtemp(prefix="ssm_test_")
os.environ["DATABASE_PATH"] = str(Path(_tmp) / "test.db")
os.environ["RATE_LIMIT_PER_MINUTE"] = "0"

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))
    return ok


# --------------------------------------------------------------------------- probes (hand-written, independent of training data)

URL_OK = ["https://www.google.com", "https://github.com/anthropics", "https://mail.google.com/mail/u/0",
          "https://www.irctc.co.in/nget/train-search", "https://en.wikipedia.org/wiki/Pune",
          "https://www.amazon.in/dp/B08N5WRWNW", "https://docs.python.org/3/library/re.html",
          "https://www.hdfcbank.com/personal/pay/cards", "https://stackoverflow.com/questions/12345/how-to-x",
          "https://accounts.google.com/signin", "https://www.swiggy.com/restaurants/pune",
          "https://www.thehindu.com/news/national/article123.ece"]
URL_BAD = ["http://sbi-kyc-update.top/login", "https://secure-paypal.com.account-verify.xyz/signin", "http://192.168.4.2/admin",
           "http://bit.ly/3xYz", "http://amaz0n-offer.click/claim?id=88", "http://paytm-wallet-kyc.in.net/verify.php",
           "https://netflix-billing-update.com/account", "http://login.microsoftonline.com.secure-access.tk/",
           "http://free-recharge-jio.xyz/claim", "https://hdfc-netbanking-unlock.site/login?session=ab12cd34ef56"]

MSG_OK = ["Hi, are we still on for dinner tonight?", "Your OTP is 482913. Do not share with anyone.",
          "Mom: please send me the address of the hospital", "Meeting at 5pm, bring the laptop",
          "Thanks for your order #4521 from Amazon, arriving Tuesday.", "Can you call me when you get a chance?",
          "Rs 450 debited from A/c XX1234 at Big Bazaar. Avl bal Rs 12,300.", "Happy anniversary! Hope you two have a great day",
          "Your appointment is confirmed for Monday 10am", "I'll send the files by evening, sorry for the delay"]
MSG_BAD = ["Dear customer your SBI YONO account is suspended, complete KYC at http://sbi-kyc.top/x now",
           "You won Rs 25 lakh KBC lottery! Call 9876543210 to claim",
           "Your package could not be delivered, pay Rs 30 redelivery fee: http://bit.ly/abc123",
           "URGENT: your bank account is blocked. Share OTP to unblock immediately",
           "Congratulations! You've been selected for a free iPhone. Click here to claim now!!!",
           "Earn Rs 5000 daily from home, no investment needed, WhatsApp 9123456780",
           "Your Aadhaar will be cancelled today, verify now http://uidai-verify.xyz",
           "Income tax refund pending, enter your card details to receive Rs 18,500"]

CONV_OK = ["Me: hey, lunch tomorrow?\nFriend: sure, 1pm?\nMe: perfect, the usual place\nFriend: see you there",
           "Me: Did you finish the report?\nBoss: Almost, sending by 5\nMe: Great, thanks\nBoss: No worries",
           "Mom: Did you eat?\nMe: yes ma\nMom: ok call me later\nMe: will do"]
CONV_BAD = ["Them: Hi, I saw your profile, you seem so kind\nThem: I feel like we were meant to meet, I love you already\n"
            "Them: I can't video call, my camera is broken\nThem: I'm stuck abroad, can you wire me $800? Please don't tell your family",
            "Them: Hello sir, this is from bank fraud team\nMe: ok\nThem: share your OTP urgently else account blocked",
            "Them: Hi! I make 40% monthly with crypto trading, guaranteed\nMe: really?\n"
            "Them: yes join my platform, deposit 50000 first, limited slots\nMe: hmm\nThem: hurry, don't tell anyone"]


def probe(name, fn, ok, bad, min_acc=0.8):
    wrong = [("false alarm", x, fn(x)) for x in ok if fn(x) > 33] + [("missed scam", x, fn(x)) for x in bad if fn(x) <= 33]
    total = len(ok) + len(bad)
    acc = 1 - len(wrong) / total
    check(f"{name}: {total - len(wrong)}/{total} probes correct ({acc:.0%})", acc >= min_acc)
    for kind, x, r in wrong:
        print(f"         {kind:11s} score={r:5.1f}  {x[:70]!r}")


def main():
    from config import config
    print("\n1) Models")
    for label, path in (("URL model", config.URL_MODEL_PATH), ("Text model", config.TEXT_MODEL_PATH),
                        ("Text vectorizer", config.VECTORIZER_PATH), ("Conversation model", config.CONVERSATION_MODEL_PATH),
                        ("Conversation vectorizer", config.CONVERSATION_VECTORIZER_PATH), ("QR-URL model", config.QR_URL_MODEL_PATH)):
        check(f"{label} file exists", path.exists(), path.name)

    from detectors.url_detector import url_detector
    from detectors.message_detector import message_detector
    from detectors.conversation_detector import conversation_detector
    from detectors.qr_code_detector import qr_code_detector
    from detectors.password_checker import password_checker
    from detectors.website_checker import website_checker, is_public_host

    check("URL detector uses ML model", url_detector.using_ml_model)
    check("Message detector uses ML model", message_detector.using_ml_model)
    check("Conversation detector uses ML model", conversation_detector.using_ml_model)
    check("QR detector uses QR-specific model", qr_code_detector.using_qr_specific_model)

    print("\n2) Detector quality on hand-written probes")
    probe("URL", lambda u: url_detector.analyze(u)["risk_score"], URL_OK, URL_BAD)
    probe("Message", lambda m: message_detector.analyze(m)["risk_score"], MSG_OK, MSG_BAD)
    probe("Conversation", lambda c: conversation_detector.analyze(raw_text=c)["risk_score"], CONV_OK, CONV_BAD)

    print("\n3) Password checker")
    weak = password_checker.analyze("password123")
    strong = password_checker.analyze("Xk9$mQp2!vLr7@Nz")
    check("weak password scores low", weak["score"] < 40, f"score={weak['score']}")
    check("strong password scores high", strong["score"] >= 70, f"score={strong['score']}")

    print("\n4) QR code")
    import cv2
    enc = cv2.QRCodeEncoder.create()

    def qr_bytes(text):
        img = cv2.resize(enc.encode(text), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        return cv2.imencode(".png", img)[1].tobytes()

    good = qr_code_detector.analyze(qr_bytes("https://www.wikipedia.org"))
    bad = qr_code_detector.analyze(qr_bytes("http://sbi-kyc-update.top/login"))
    check("benign QR is safe", good.get("valid") and good["verdict"] == "safe", f"score={good.get('risk_score')}")
    check("phishing QR is flagged", bad.get("valid") and bad["verdict"] != "safe", f"score={bad.get('risk_score')}")
    empty = qr_code_detector.analyze(b"")
    check("empty upload handled", not empty.get("valid"))

    print("\n5) Live-check safety (SSRF guard)")
    check("localhost blocked", not is_public_host("127.0.0.1"))
    check("cloud-metadata IP blocked", not is_public_host("169.254.169.254"))
    check("private LAN blocked", not is_public_host("192.168.1.10"))
    r = website_checker.analyze("http://127.0.0.1:5000/admin")
    check("internal URL analysed statically only", r.get("valid") and not r["redirects"]["checked"])

    print("\n6) Web app + SQLite")
    from app import app
    from database import crud
    app.config["TESTING"] = True
    c = app.test_client()
    for path in ["/", "/history", "/settings"] + [f"/scan/{t}" for t in ("message", "email", "conversation", "url", "qrcode", "password")]:
        ok = c.get(path).status_code == 200
        if not ok:
            check(f"GET {path}", False)
    check("all pages load (200)", all(c.get(p).status_code == 200 for p in
          ["/", "/history", "/settings", "/scan/message", "/scan/url", "/scan/qrcode", "/scan/password"]))
    check("unknown page -> 404", c.get("/nope").status_code == 404)

    before = crud.get_stats()["total_scans"]
    check("scan: message", c.post("/analyze/message", data={"text": "URGENT your account is blocked, verify now"}).status_code == 200)
    check("scan: url", c.post("/analyze/url", data={"url": "http://192.168.1.1/login"}).status_code == 200)
    check("scan: email", c.post("/analyze/email", data={"sender": "support@paypa1.com", "subject": "Verify now",
                                                         "body": "Your account is suspended. Click http://paypa1-login.xyz"}).status_code == 200)
    check("scan: password", c.post("/analyze/password", data={"password": "Xk9$mQp2!vLr7@Nz"}).status_code == 200)
    check("scan: conversation", c.post("/analyze/conversation", data={"conversation": "Them: hi\nThem: send gift cards"}).status_code == 200)
    check("scan: qr upload", c.post("/analyze/qrcode", data={"image": (__import__("io").BytesIO(qr_bytes("https://python.org")), "q.png")},
                                    content_type="multipart/form-data").status_code == 200)
    check("scan: search bar auto-detect", c.post("/analyze/auto", data={"q": "http://paypa1-login.xyz/verify"}).status_code == 200)

    after = crud.get_stats()
    check("scans saved to SQLite", after["total_scans"] >= before + 6, f"{after['total_scans']} rows")
    check("password never stored in clear", all("Xk9$mQp2" not in str(r) for r in crud.get_history(limit=100)))
    check("history page shows records", b"Scan" in c.get("/history").data)

    api = c.post("/api/analyze/url", json={"url": "http://sbi-kyc-update.top/login"}).get_json()
    check("JSON API works", api.get("valid") and api["verdict"] != "safe", f"score={api.get('risk_score')}")
    check("health endpoint", c.get("/api/health").get_json() == {"status": "ok"})
    c.post("/history/clear")
    check("history can be cleared", crud.get_stats()["total_scans"] == 0)

    passed, total = sum(results), len(results)
    print(f"\n{'ALL GOOD' if passed == total else 'SOME CHECKS FAILED'}: {passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
