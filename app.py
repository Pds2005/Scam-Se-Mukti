"""
Scam Se Mukti — Flask application entry point.

Pages:
    GET  /                      -> dashboard (quick scan, status, recent activity)
    GET  /scan/<tool>           -> scan form for one tool
    GET  /history               -> scan history list
    GET  /settings              -> theme + data settings

Scan endpoints (POST):
    /analyze/url  /analyze/message  /analyze/email  /analyze/password
    /analyze/website  /analyze/conversation  /analyze/qrcode
    /analyze/auto               -> the top search bar: guesses link / message / chat
                                   (or obeys the `kind` the user picked in the dropdown)

JSON API: /api/analyze/{url,message,password,website,conversation,qrcode}, /api/health
"""

import re
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from flask import (
    Flask, render_template, request, jsonify, redirect, url_for, flash, abort,
)

from config import config
from database.database import init_db
from database import crud

from detectors.url_detector import url_detector
from detectors.message_detector import message_detector
from detectors.email_detector import email_detector
from detectors.password_checker import password_checker
from detectors.website_checker import website_checker
from detectors.conversation_detector import conversation_detector
from detectors.qr_code_detector import qr_code_detector

from explainability.risk_explainer import risk_explainer
from explainability.recommendation_engine import recommendation_engine


# Sidebar / quick-scan tools, in display order.
TOOLS = [
    {"key": "message", "input": "Paste text", "label": "SMS / Message", "icon": "message",
     "desc": "Scan text messages for scams, fraud and malicious links."},
    {"key": "email", "input": "Paste email", "label": "Email", "icon": "mail",
     "desc": "Analyze emails for phishing, spoofing and suspicious content."},
    {"key": "conversation", "input": "Paste chat", "label": "Conversation", "icon": "chat",
     "desc": "Detect scam patterns and manipulation tactics in chats/calls."},
    {"key": "url", "input": "Paste link", "label": "URL", "icon": "link",
     "desc": "Check websites for phishing, malware and malicious activity."},
    {"key": "qrcode", "input": "Upload image", "label": "QR Code", "icon": "qr",
     "desc": "Scan QR codes for malicious links or hidden content."},
    {"key": "password", "input": "Type password", "label": "Password Checker", "icon": "lock",
     "desc": "Check password strength and get security recommendations."},
]
TOOL_BY_KEY = {t["key"]: t for t in TOOLS}

# How each scan type is named / iconed in history and recent activity.
TYPE_META = {
    "message": ("SMS Scan", "message"),
    "email": ("Email Scan", "mail"),
    "conversation": ("Conversation Scan", "chat"),
    "url": ("URL Scan", "link"),
    "website": ("Website Scan", "link"),
    "qrcode": ("QR Code Scan", "qr"),
    "password": ("Password Scan", "lock"),
}

# Internal verdicts -> what the user sees.
VERDICT_LABEL = {"safe": "Safe", "suspicious": "Medium Risk", "dangerous": "High Risk"}

URL_LIKE = re.compile(r"^(https?://\S+|www\.\S+|[\w-]+(\.[\w-]+)+(/\S*)?)$", re.I)


CHAT_LINE = re.compile(r"^\s*[\w .'-]{1,24}:\s+\S")


def guess_kind(q: str) -> str:
    """Best guess for what pasted text is: a bare link, a multi-line chat, or a single message."""
    if URL_LIKE.match(q):
        return "url"
    lines = [ln for ln in q.splitlines() if ln.strip()]
    if len(lines) >= 3 and sum(1 for ln in lines if CHAT_LINE.match(ln)) >= 2:
        return "conversation"
    return "message"


def _verdict_from_risk(risk: float) -> str:
    if risk <= config.RISK_LOW_MAX:
        return "safe"
    if risk <= config.RISK_MEDIUM_MAX:
        return "suspicious"
    return "dangerous"


def _time_ago(value) -> str:
    if not value:
        return ""
    try:
        dt = datetime.fromisoformat(value) if isinstance(value, str) else value
    except ValueError:
        return str(value)
    if dt.tzinfo is None:  # stored as naive UTC
        dt = dt.replace(tzinfo=timezone.utc)
    seconds = int((datetime.now(timezone.utc) - dt).total_seconds())
    if seconds < 60:
        return "just now"
    for unit, size in (("day", 86400), ("hour", 3600), ("min", 60)):
        if seconds >= size:
            n = seconds // size
            suffix = "s" if unit != "min" and n != 1 else ""
            return f"{n} {unit}{suffix} ago"
    return "just now"


def _models_loaded() -> tuple:
    paths = [config.URL_MODEL_PATH, config.TEXT_MODEL_PATH, config.CONVERSATION_MODEL_PATH,
             config.QR_URL_MODEL_PATH]
    return sum(1 for p in paths if p.exists()), len(paths)


def _overview(stats: dict) -> dict:
    """Threat overview numbers + a CSS conic-gradient for the donut."""
    by_verdict = stats.get("by_verdict", {})
    high = by_verdict.get("dangerous", 0)
    medium = by_verdict.get("suspicious", 0)
    low = by_verdict.get("safe", 0)
    total = high + medium + low
    if total == 0:
        gradient = "conic-gradient(var(--ring-empty) 0 360deg)"
    else:
        a = high / total * 360
        b = a + medium / total * 360
        gradient = (f"conic-gradient(var(--high) 0 {a:.1f}deg, "
                    f"var(--medium) {a:.1f}deg {b:.1f}deg, var(--low) {b:.1f}deg 360deg)")
    pct = lambda n: round(n / total * 100) if total else 0
    return {"high": high, "medium": medium, "low": low, "total": total, "gradient": gradient,
            "high_pct": pct(high), "medium_pct": pct(medium), "low_pct": pct(low)}


def create_app():
    app = Flask(__name__)
    app.config.from_object(config)

    try:
        init_db()   # creates data/scam_se_mukti.db on first run
    except Exception as exc:
        app.logger.warning(f"Database not initialized: {exc}")

    # ---------- basic hardening (no extra dependencies) ----------

    hits = defaultdict(deque)   # ip -> timestamps of recent POSTs (per worker process)

    @app.before_request
    def rate_limit():
        limit = config.RATE_LIMIT_PER_MINUTE
        if not limit or request.method != "POST":
            return None
        ip = request.remote_addr or "?"
        if config.TRUST_PROXY:   # only when running behind your own reverse proxy
            ip = request.headers.get("X-Forwarded-For", ip).split(",")[0].strip()
        now, window = time.time(), hits[ip]
        while window and now - window[0] > 60:
            window.popleft()
        if not window and len(hits) > 5000:
            hits.clear()   # crude memory guard
        if len(window) >= limit:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Too many requests, slow down."}), 429
            return render_template("error.html", code=429,
                                   message="Too many scans in a short time. Please wait a minute."), 429
        window.append(now)
        return None

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        return resp

    # ---------- template helpers ----------

    app.jinja_env.filters["time_ago"] = _time_ago
    app.jinja_env.filters["verdict_label"] = lambda v: VERDICT_LABEL.get(v, (v or "").capitalize())
    app.jinja_env.filters["type_label"] = lambda t: TYPE_META.get(t, (str(t).capitalize() + " Scan", "shield"))[0]
    app.jinja_env.filters["type_icon"] = lambda t: TYPE_META.get(t, ("", "shield"))[1]

    @app.context_processor
    def inject_globals():
        alerts, alert_count = [], 0
        try:
            alerts = crud.get_history(limit=5, verdict="dangerous")
            alert_count = len(alerts)
        except Exception:
            pass
        return {
            "app_name": config.APP_NAME,
            "app_version": config.APP_VERSION,
            "tools": TOOLS,
            "alerts": alerts,
            "alert_count": alert_count,
        }

    def _safe(fn, default, *args, **kwargs):
        """Run a DB call; if the database is down, return `default` instead of a 500."""
        try:
            return fn(*args, **kwargs), True
        except Exception as exc:
            app.logger.warning(f"Database unavailable: {exc}")
            return default, False

    def _json_safe(obj):
        """Strip anything non-JSON-serializable (defensive) before DB storage."""
        import json
        try:
            json.dumps(obj)
            return obj
        except TypeError:
            return json.loads(json.dumps(obj, default=str))

    def _finish(scan_type: str, result: dict, raw_input_summary: str):
        """Explain, recommend, persist, and render a scan result."""
        explanation = risk_explainer.explain(scan_type, result)
        recommendations = recommendation_engine.recommend(scan_type, result)

        if result.get("valid"):
            risk = result.get("risk_score", 100 - result.get("score", 0))
            verdict = result.get("verdict") or _verdict_from_risk(risk)
            try:
                crud.create_scan(
                    scan_type=scan_type,
                    input_summary=raw_input_summary,
                    risk_score=risk,
                    verdict=verdict,
                    details=_json_safe(result),
                )
            except Exception as exc:
                app.logger.warning(f"Could not save scan to history: {exc}")

        return render_template(
            "result.html",
            scan_type=scan_type,
            result=result,
            explanation=explanation,
            recommendations=recommendations,
        )

    # ---------- pages ----------

    @app.route("/")
    def index():
        days = request.args.get("range", "7")
        days = int(days) if days in ("7", "30") else None
        stats, db_ok = _safe(crud.get_stats, {"total_scans": 0, "by_type": {}, "by_verdict": {},
                                              "average_risk_score": 0}, days=days)
        recent, _ = _safe(crud.get_history, [], limit=5)
        overall, _ = _safe(crud.get_stats, stats)
        loaded, total_models = _models_loaded()
        return render_template(
            "index.html",
            stats=overall,
            overview=_overview(stats),
            threats=overall["by_verdict"].get("dangerous", 0) + overall["by_verdict"].get("suspicious", 0),
            recent=recent,
            range_days=str(days) if days else "all",
            db_ok=db_ok,
            models_loaded=loaded,
            models_total=total_models,
        )

    @app.route("/dashboard")
    def dashboard():
        return redirect(url_for("index"))

    @app.route("/scan/<tool>")
    def scan_page(tool):
        if tool not in TOOL_BY_KEY:
            abort(404)
        return render_template("scan.html", tool=TOOL_BY_KEY[tool])

    @app.route("/history")
    def history():
        scan_type = request.args.get("type") or None
        try:
            page = max(int(request.args.get("page", 1)), 1)
        except ValueError:
            page = 1
        per_page = 20
        records, db_ok = _safe(crud.get_history, [], limit=per_page,
                               offset=(page - 1) * per_page, scan_type=scan_type)
        return render_template("history.html", records=records, page=page, scan_type=scan_type,
                               db_ok=db_ok, has_next=len(records) == per_page,
                               filter_types=list(TYPE_META.keys()))

    @app.route("/history/<int:scan_id>")
    def history_detail(scan_id):
        record, _ = _safe(crud.get_scan_by_id, None, scan_id)
        if not record:
            return jsonify({"error": "Not found"}), 404
        return jsonify(record)

    @app.route("/history/clear", methods=["POST"])
    def history_clear():
        _, ok = _safe(crud.clear_history, 0)
        flash("History cleared." if ok else "Could not clear history: database unavailable.")
        return redirect(url_for("history"))

    @app.route("/settings")
    def settings():
        return render_template("settings.html")

    # ---------- analysis endpoints ----------

    @app.route("/analyze/url", methods=["POST"])
    def analyze_url():
        url = request.form.get("url", "")
        if request.form.get("live") == "1":
            return _finish("website", website_checker.analyze(url), url)
        return _finish("url", url_detector.analyze(url), url)

    @app.route("/analyze/message", methods=["POST"])
    def analyze_message():
        text = request.form.get("text", "")
        return _finish("message", message_detector.analyze(text), text[:200])

    @app.route("/analyze/email", methods=["POST"])
    def analyze_email():
        sender = request.form.get("sender", "")
        subject = request.form.get("subject", "")
        body = request.form.get("body", "")
        reply_to = request.form.get("reply_to", "")
        result = email_detector.analyze(sender, subject, body, reply_to)
        return _finish("email", result, f"From: {sender} | Subject: {subject}"[:200])

    @app.route("/analyze/password", methods=["POST"])
    def analyze_password():
        password = request.form.get("password", "")
        result = password_checker.analyze(password)
        # Never store the raw password — store only a redacted placeholder.
        return _finish("password", result, f"(redacted password, length={len(password)})")

    @app.route("/analyze/website", methods=["POST"])
    def analyze_website():
        url = request.form.get("url", "")
        return _finish("website", website_checker.analyze(url), url)

    @app.route("/analyze/conversation", methods=["POST"])
    def analyze_conversation():
        text = request.form.get("conversation", "") or request.form.get("text", "")
        return _finish("conversation", conversation_detector.analyze(raw_text=text), text[:200])

    @app.route("/analyze/qrcode", methods=["POST"])
    def analyze_qrcode():
        file = request.files.get("image")
        deep = request.form.get("deep", "").lower() == "true"
        result = qr_code_detector.analyze(file.read() if file else b"", deep=deep)
        name = file.filename if file and file.filename else "uploaded image"
        return _finish("qrcode", result, f"QR code image: {name}"[:200])

    @app.route("/analyze/auto", methods=["POST"])
    def analyze_auto():
        """Top search bar: paste anything.

        `kind` (url / website / message / conversation) is what the person picked in the
        dropdown; when empty we guess from the text itself.
        """
        q = (request.form.get("q") or "").strip()
        if not q:
            return redirect(url_for("index"))
        kind = request.form.get("kind") or guess_kind(q)
        if kind == "website":
            return _finish("website", website_checker.analyze(q), q)
        if kind == "url":
            return _finish("url", url_detector.analyze(q), q)
        if kind == "conversation":
            return _finish("conversation", conversation_detector.analyze(raw_text=q), q[:200])
        return _finish("message", message_detector.analyze(q), q[:200])

    # ---------- JSON API (optional programmatic access) ----------

    @app.route("/api/analyze/url", methods=["POST"])
    def api_analyze_url():
        data = request.get_json(force=True, silent=True) or {}
        return jsonify(url_detector.analyze(data.get("url", "")))

    @app.route("/api/analyze/message", methods=["POST"])
    def api_analyze_message():
        data = request.get_json(force=True, silent=True) or {}
        return jsonify(message_detector.analyze(data.get("text", "")))

    @app.route("/api/analyze/password", methods=["POST"])
    def api_analyze_password():
        data = request.get_json(force=True, silent=True) or {}
        return jsonify(password_checker.analyze(data.get("password", "")))

    @app.route("/api/analyze/website", methods=["POST"])
    def api_analyze_website():
        data = request.get_json(force=True, silent=True) or {}
        return jsonify(website_checker.analyze(data.get("url", "")))

    @app.route("/api/analyze/conversation", methods=["POST"])
    def api_analyze_conversation():
        data = request.get_json(force=True, silent=True) or {}
        return jsonify(conversation_detector.analyze(
            raw_text=data.get("text"), messages=data.get("messages")))

    @app.route("/api/analyze/qrcode", methods=["POST"])
    def api_analyze_qrcode():
        file = request.files.get("image")
        deep = request.form.get("deep", "").lower() == "true"
        return jsonify(qr_code_detector.analyze(file.read() if file else b"", deep=deep))

    @app.route("/api/health")
    def api_health():
        return jsonify({"status": "ok"})

    @app.errorhandler(404)
    def not_found(e):
        return render_template("error.html", code=404,
                               message="That page doesn't exist."), 404

    @app.errorhandler(413)
    def too_large(e):
        return render_template("error.html", code=413,
                               message="That file is too large (limit is 8 MB)."), 413

    return app


app = create_app()

if __name__ == "__main__":
    # For real use:  python run.py start   (uses a production server when available)
    app.run(host="127.0.0.1", port=5000, debug=config.DEBUG)
