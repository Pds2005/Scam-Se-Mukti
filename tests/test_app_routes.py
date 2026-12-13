"""Smoke tests for the web pages. They also prove the app degrades gracefully
(no 500s) when the database isn't reachable."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pytest

from app import app


@pytest.fixture(scope="module")
def client():
    app.config["TESTING"] = True
    return app.test_client()


@pytest.mark.parametrize("path", ["/", "/history", "/settings"] +
                         [f"/scan/{t}" for t in
                          ("message", "email", "conversation", "url", "qrcode", "password")])
def test_pages_load(client, path):
    assert client.get(path).status_code == 200


def test_branding(client):
    html = client.get("/").data.decode()
    assert "Scam Se Mukti" in html
    assert "No login" in html
    assert "user-chip" not in html  # no accounts: nothing to sign in to


def test_unknown_tool_and_page_404(client):
    assert client.get("/scan/nope").status_code == 404
    assert client.get("/definitely-not-a-page").status_code == 404


def test_scan_posts_render_results(client):
    r = client.post("/analyze/message", data={"text": "URGENT your account is blocked, verify now"})
    assert r.status_code == 200 and b"Result" in r.data
    assert client.post("/analyze/url", data={"url": "http://192.168.1.1/login"}).status_code == 200
    r = client.post("/analyze/password", data={"password": "Xk9$mQp2!vLr7@Nz"})
    assert r.status_code == 200 and b"STRONG" in r.data
    r = client.post("/analyze/conversation", data={"conversation": "Them: hi\nThem: send gift cards"})
    assert r.status_code == 200


def test_search_bar_auto_detect(client):
    assert client.post("/analyze/auto", data={"q": "http://paypa1-login.xyz/verify"}).status_code == 200
    assert client.post("/analyze/auto", data={"q": "You won a prize, send your OTP"}).status_code == 200
    assert client.post("/analyze/auto", data={"q": ""}).status_code == 302


def test_search_bar_kind_and_guess(client):
    from app import guess_kind
    assert guess_kind("https://example.com/a") == "url"
    assert guess_kind("hello, you won a prize") == "message"
    assert guess_kind("Them: hi\nMe: hello\nThem: send gift cards") == "conversation"
    for kind in ("url", "website", "message", "conversation"):
        r = client.post("/analyze/auto", data={"q": "example.com/login", "kind": kind})
        assert r.status_code == 200


def test_screenshot_tool_removed(client):
    assert client.get("/scan/screenshot").status_code == 404
    assert client.post("/analyze/screenshot", data={}).status_code in (404, 405)


def test_missing_uploads_give_friendly_errors(client):
    for ep in ("qrcode",):
        r = client.post(f"/analyze/{ep}", data={}, content_type="multipart/form-data")
        assert r.status_code == 200 and b"alert-error" in r.data


def test_api_health(client):
    assert client.get("/api/health").get_json() == {"status": "ok"}
