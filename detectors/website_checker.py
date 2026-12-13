"""
WebsiteChecker: live checks against a website in addition to static
URL-string analysis: SSL validity, domain age (WHOIS), redirect chain.
"""

import ipaddress
import ssl
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

sys.path.append(str(Path(__file__).resolve().parent.parent))

import requests

from config import config
from utils.validators import is_valid_url, normalize_url
from detectors.url_detector import url_detector

try:
    import whois as whois_lib
except ImportError:
    whois_lib = None


def is_public_host(hostname: str) -> bool:
    """SSRF guard: True only if every address the host resolves to is public.
    Blocks localhost, private LAN ranges, link-local (cloud metadata) etc."""
    if not hostname:
        return False
    try:
        infos = socket.getaddrinfo(hostname, None)
    except OSError:
        return False
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0].split("%")[0])
        except ValueError:
            return False
        if not ip.is_global:
            return False
    return bool(infos)


class WebsiteChecker:
    def analyze(self, url: str) -> dict:
        if not is_valid_url(url):
            return {"valid": False, "error": "Not a syntactically valid URL."}

        url = normalize_url(url)
        hostname = urlparse(url).hostname

        static_analysis = url_detector.analyze(url)

        if not config.ENABLE_LIVE_CHECKS:
            return self._static_only(url, static_analysis, "Live checks are disabled on this server.")
        if not is_public_host(hostname):
            return self._static_only(
                url, static_analysis,
                "Live checks skipped: host is not reachable on the public internet "
                "(or resolves to a private/internal address).")

        ssl_info = self._check_ssl(hostname)
        domain_age = self._check_domain_age(hostname)
        redirect_info = self._check_redirects(url)

        live_flags = []
        if ssl_info.get("checked") and not ssl_info.get("valid"):
            live_flags.append("Invalid or missing SSL certificate")
        if domain_age.get("checked") and domain_age.get("age_days") is not None:
            if domain_age["age_days"] < 90:
                live_flags.append(
                    f"Domain registered only {domain_age['age_days']} day(s) ago "
                    "(very new domains are frequently used for phishing)"
                )
        if redirect_info.get("checked") and redirect_info.get("cross_domain_redirect"):
            live_flags.append("Redirects to a different domain than requested")
        if redirect_info.get("checked") and redirect_info.get("num_redirects", 0) >= 3:
            live_flags.append(f"Unusually long redirect chain ({redirect_info['num_redirects']} hops)")

        static_score = static_analysis.get("risk_score", 0) if static_analysis.get("valid") else 0
        live_score = min(len(live_flags) * 20, 60)
        combined_score = round(min(0.6 * static_score + 0.4 * live_score + (live_score if not static_analysis.get("valid") else 0), 100), 2)

        return {
            "valid": True,
            "input": url,
            "risk_score": combined_score,
            "verdict": self._verdict(combined_score),
            "static_url_analysis": static_analysis,
            "ssl": ssl_info,
            "domain_age": domain_age,
            "redirects": redirect_info,
            "live_flags": live_flags,
        }

    def _static_only(self, url: str, static_analysis: dict, note: str) -> dict:
        score = static_analysis.get("risk_score", 0) if static_analysis.get("valid") else 0
        return {
            "valid": True,
            "input": url,
            "risk_score": score,
            "verdict": self._verdict(score),
            "static_url_analysis": static_analysis,
            "ssl": {"checked": False},
            "domain_age": {"checked": False},
            "redirects": {"checked": False},
            "live_flags": [],
            "note": note,
        }

    @staticmethod
    def _verdict(risk_score: float) -> str:
        if risk_score <= config.RISK_LOW_MAX:
            return "safe"
        if risk_score <= config.RISK_MEDIUM_MAX:
            return "suspicious"
        return "dangerous"

    @staticmethod
    def _check_ssl(hostname: str) -> dict:
        if not hostname:
            return {"checked": False}
        try:
            ctx = ssl.create_default_context()
            with socket.create_connection((hostname, 443), timeout=config.REQUEST_TIMEOUT_SECONDS) as sock:
                with ctx.wrap_socket(sock, server_hostname=hostname) as ssock:
                    cert = ssock.getpeercert()
                    not_after = datetime.strptime(cert["notAfter"], "%b %d %H:%M:%S %Y %Z")
                    is_expired = not_after.replace(tzinfo=timezone.utc) < datetime.now(timezone.utc)
                    return {
                        "checked": True,
                        "valid": not is_expired,
                        "issuer": dict(x[0] for x in cert.get("issuer", [])),
                        "expires": cert.get("notAfter"),
                    }
        except Exception as exc:
            return {"checked": True, "valid": False, "error": str(exc)}

    @staticmethod
    def _check_domain_age(hostname: str) -> dict:
        if not hostname or whois_lib is None:
            return {"checked": False, "reason": "python-whois not installed or no hostname"}
        try:
            w = whois_lib.whois(hostname)
            creation_date = w.creation_date
            if isinstance(creation_date, list):
                creation_date = creation_date[0]
            if not creation_date:
                return {"checked": True, "age_days": None, "reason": "No creation date in WHOIS record"}
            if creation_date.tzinfo is None:
                creation_date = creation_date.replace(tzinfo=timezone.utc)
            age_days = (datetime.now(timezone.utc) - creation_date).days
            return {"checked": True, "age_days": age_days, "created": str(creation_date)}
        except Exception as exc:
            return {"checked": True, "age_days": None, "error": str(exc)}

    @staticmethod
    def _check_redirects(url: str, max_hops: int = 8) -> dict:
        """Follow redirects by hand so every hop can be checked against the SSRF guard."""
        headers = {"User-Agent": "ScamSeMukti/1.1"}
        current, hops = url, 0
        try:
            while True:
                host = urlparse(current).hostname
                if not is_public_host(host):
                    return {"checked": True, "error": "Redirect points to a non-public host; not followed.",
                            "num_redirects": hops, "final_url": current,
                            "cross_domain_redirect": urlparse(url).netloc != urlparse(current).netloc}
                resp = requests.get(current, timeout=config.REQUEST_TIMEOUT_SECONDS,
                                    allow_redirects=False, headers=headers, stream=True)
                location = resp.headers.get("Location")
                status = resp.status_code
                resp.close()
                if status in (301, 302, 303, 307, 308) and location and hops < max_hops:
                    current = requests.compat.urljoin(current, location)
                    hops += 1
                    continue
                return {
                    "checked": True,
                    "num_redirects": hops,
                    "final_url": current,
                    "cross_domain_redirect": urlparse(url).netloc != urlparse(current).netloc,
                    "status_code": status,
                }
        except Exception as exc:
            return {"checked": True, "error": str(exc), "num_redirects": hops, "cross_domain_redirect": False}


website_checker = WebsiteChecker()
