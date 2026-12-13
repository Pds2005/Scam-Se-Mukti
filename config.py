"""
Central configuration for Scam Se Mukti.
All values can be overridden via environment variables / a .env file.

Storage is SQLite (a single file under data/) — nothing to install or set up.
"""

import os
import secrets
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _secret_key() -> str:
    """Use SECRET_KEY from the environment, else generate one once and keep it on disk
    (so flash messages / sessions survive restarts without any manual setup)."""
    env = os.getenv("SECRET_KEY")
    if env:
        return env
    key_file = DATA_DIR / ".secret_key"
    try:
        if key_file.exists():
            return key_file.read_text().strip()
        key = secrets.token_hex(32)
        key_file.write_text(key)
        return key
    except OSError:
        return secrets.token_hex(32)


class Config:
    APP_NAME = "Scam Se Mukti"
    APP_VERSION = "1.1"

    # --- Flask ---
    SECRET_KEY = _secret_key()
    # Safe default: debug OFF. Set FLASK_DEBUG=true only on your own machine.
    DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    # --- SQLite ---
    DATABASE_PATH = Path(os.getenv("DATABASE_PATH", DATA_DIR / "scam_se_mukti.db"))

    # --- Paths ---
    MODELS_DIR = BASE_DIR / "models"
    DATASETS_DIR = BASE_DIR / "datasets"

    URL_MODEL_PATH = MODELS_DIR / "phishing_url_model.pkl"
    TEXT_MODEL_PATH = MODELS_DIR / "scam_text_model.pkl"
    VECTORIZER_PATH = MODELS_DIR / "vectorizer.pkl"

    # Conversation-level scam classifier
    CONVERSATION_MODEL_PATH = MODELS_DIR / "conversation_scam_model.pkl"
    CONVERSATION_VECTORIZER_PATH = MODELS_DIR / "conversation_vectorizer.pkl"

    # URL model trained specifically on URLs recovered from QR code images
    QR_URL_MODEL_PATH = MODELS_DIR / "qr_url_model.pkl"

    # --- Risk thresholds (0-100 score) ---
    RISK_LOW_MAX = 33
    RISK_MEDIUM_MAX = 66
    # >66 = high risk

    # --- Misc ---
    MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # 8 MB upload limit (QR code images)
    REQUEST_TIMEOUT_SECONDS = 6

    # Simple per-IP rate limit on scan POSTs (requests per minute). 0 disables.
    RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))

    # Set TRUST_PROXY=true only if the app sits behind your own reverse proxy (nginx, Caddy...)
    TRUST_PROXY = os.getenv("TRUST_PROXY", "false").lower() == "true"

    # Live website checks make the *server* fetch a user-supplied URL.
    # Set ENABLE_LIVE_CHECKS=false to turn that off entirely on a public deployment.
    ENABLE_LIVE_CHECKS = os.getenv("ENABLE_LIVE_CHECKS", "true").lower() == "true"


config = Config()
