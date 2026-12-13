---
title: Scam Se Mukti
emoji: 🛡️
colorFrom: indigo
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# Scam Se Mukti 🛡️

*"Scam se mukti" = freedom from scams.* A Flask web app that checks messages, emails, chats, URLs,
websites, QR codes and passwords, and explains every verdict in plain language.

**Zero external setup:** SQLite for storage (a single file, created automatically), sample datasets
bundled, models train in about 20 seconds.

## Quick start (3 commands)

```bash
pip install -r requirements.txt
python run.py setup     # prepares data, trains all 4 models, creates the SQLite DB
python run.py test      # self-test (models, detectors, pages, database)
python run.py start     # http://localhost:5000
```

Or everything at once: `python run.py all`

Python 3.10+ recommended. Works on Windows / Linux / macOS (`waitress` is the production server).

## About the bundled data (read this)

The sample datasets in `datasets/` are **synthetic** (template-generated, India-flavoured: UPI, KYC,
Aadhaar, OTP scams...). They exist so the whole pipeline runs offline with one command.
Accuracy numbers printed during training on this data (≈99–100 %) are **not** real-world accuracy.

For real accuracy, use the real public datasets:

```bash
python run.py setup --real      # needs internet
```

This downloads the UCI SMS Spam Collection and the PhiUSIIL URL dataset automatically (the
conversation dataset too if `pip install datasets`). QR images need a manual Kaggle download — see
`datasets/README.md`. Your sample files are backed up in `datasets/sample/`. If a download fails the
sample data stays in use. Training on the full PhiUSIIL (235k URLs) takes a few minutes.

## What's inside

| Tool | How it works |
|---|---|
| URL | RandomForest on 25 lexical features (IP host, `@`, shorteners, suspicious TLD, brand impersonation, entropy...) |
| Message / SMS | TF-IDF + Logistic Regression, plus link analysis of embedded URLs |
| Email | Header heuristics (display-name / Reply-To mismatch, brand impersonation) + body analysis |
| Conversation | Whole-thread analysis: romance, investment, job, tech-support/authority scams + trained model |
| QR code | OpenCV decoding, URL / wallet / WiFi payload analysis, QR-specific URL model |
| Website (live) | SSL, WHOIS domain age, redirect chain — with an SSRF guard (internal addresses are never contacted) |
| Password | Entropy + common-password and "common word + digits/year" detection (nothing stored) |

Every result includes reasons and recommended actions. Scan history and dashboard live in SQLite.

## Configuration (all optional — `.env` or environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `PORT` / `HOST` | `5000` / `0.0.0.0` | Server bind |
| `SECRET_KEY` | auto-generated, saved in `data/.secret_key` | Flask secret |
| `DATABASE_PATH` | `data/scam_se_mukti.db` | SQLite file location |
| `ENABLE_LIVE_CHECKS` | `true` | Set `false` to disable server-side fetching of user URLs |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-IP limit on scan POSTs (`0` = off) |
| `TRUST_PROXY` | `false` | `true` only behind your own reverse proxy (uses `X-Forwarded-For`) |
| `FLASK_DEBUG` | `false` | Never enable on a public server |

## Deploying

* **Any VPS / VM / Render / Railway / PythonAnywhere-style host:** `pip install -r requirements.txt && python run.py setup && python run.py start`
* **Docker:** `docker build -t scam-se-mukti . && docker run -p 5000:5000 -v ssm-data:/app/data scam-se-mukti`
  (mount `/app/data` so history survives restarts).
* Put it behind HTTPS (Caddy / nginx / your host's TLS) for public use.
* SQLite is plenty for a single-server app. Run it as one process with threads (the default here).

## API

```bash
curl -X POST http://localhost:5000/api/analyze/url -H "Content-Type: application/json" -d '{"url": "http://192.168.1.1/login"}'
curl -X POST http://localhost:5000/api/analyze/message -H "Content-Type: application/json" -d '{"text": "Your KYC expires today, click http://bit.ly/x"}'
curl -X POST http://localhost:5000/api/analyze/qrcode -F "image=@qrcode.png"
```
Also: `/api/analyze/{website,conversation,password}`, `/api/health`.

## Tests

`python run.py test` runs `selftest.py` (no extra packages). The pytest suite in `tests/` also works:
`pip install -r requirements-optional.txt && pytest tests/ -v`.

## Known limits

* Heuristic + ML signals, not a guarantee: a "Safe" verdict does not prove something is safe.
* No login/accounts: scan history is shared by everyone who uses the instance.
* The conversation model is trained mostly on call-style scams; romance/investment detection leans on keyword heuristics.
* Rate limiting is in-memory per process; for heavy public traffic add limits at your reverse proxy too.

## Privacy
Passwords are analysed in memory and never stored (only a redacted placeholder). Live website checks
make outbound requests (SSL, HTTP, WHOIS) to the URL you submit.
