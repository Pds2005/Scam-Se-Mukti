"""Tests for the SQLite layer, the SSRF guard, the built-in domain splitter and the password upgrade."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from database import crud
from database.database import init_db
from detectors.password_checker import PasswordChecker
from detectors.website_checker import is_public_host
from utils.domain import extract


def test_crud_roundtrip():
    init_db()
    crud.clear_history()
    rec = crud.create_scan("url", "http://x.test", 80.0, "dangerous", {"a": 1})
    assert rec["id"] and rec["details"] == {"a": 1}
    assert crud.get_scan_by_id(rec["id"])["verdict"] == "dangerous"
    assert crud.get_stats()["by_verdict"] == {"dangerous": 1}
    assert crud.get_history(verdict="safe") == []
    assert crud.delete_scan(rec["id"]) is True
    assert crud.get_stats()["total_scans"] == 0


def test_ssrf_guard_blocks_internal_hosts():
    for host in ("127.0.0.1", "localhost", "10.0.0.5", "192.168.1.1", "169.254.169.254"):
        assert not is_public_host(host)
    assert not is_public_host("")


def test_domain_extract():
    e = extract("http://a.b.example.co.uk/x")
    assert (e.subdomain, e.domain, e.suffix) == ("a.b", "example", "co.uk")
    assert extract("http://192.168.0.1/x").domain == "192.168.0.1"
    assert extract("paypal.com@evil.xyz/login").suffix == "xyz"


def test_password_common_word_variants_are_weak():
    c = PasswordChecker()
    for pw in ("Password@123", "Summer2024!", "P@ssw0rd", "iloveyou1"):
        assert c.analyze(pw)["score"] <= 25, pw
    assert c.analyze("Xk9$mQp2!vLr7@Nz")["score"] >= 70
