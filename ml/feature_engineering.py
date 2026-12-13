"""
Shared feature-engineering helpers for the training scripts in ml/.

This module knows how to load THREE dataset shapes:

1. PhiUSIIL Phishing URL Dataset (UCI #967)
   -> a single CSV with a raw "URL" column and a "label" column
      (1 = legitimate, 0 = phishing per the official UCI docs — note this
      is the OPPOSITE polarity of this project's convention, where
      label 1 = phishing. `load_phiusiil_dataset()` flips it automatically.)
   -> Has a raw URL string per row, so our 20 lexical/structural features
      (utils/url_features.py) can be computed directly from it. This is
      the dataset `train_url_model.py` uses by default.

2. Generic two-file format (phishing_urls.csv / legitimate_urls.csv)
   -> kept for backward compatibility / custom datasets with a "url" column.

3. UCI SMS Spam Collection
   -> a CSV (commonly named spam.csv) with "v1" (ham/spam) and "v2" (text)
      columns, typically latin-1 / ISO-8859-1 encoded, plus some blank
      "Unnamed: N" junk columns. `load_sms_spam_dataset()` auto-detects
      this shape as well as a plain text/label CSV.

NOTE on the classic "UCI Phishing Websites Dataset" (30 pre-computed
features, UCI #327): it does NOT include the raw URL string at all —
only already-engineered categorical features (SSL state, web traffic
rank, page rank, etc.), many of which require live page scraping /
WHOIS / third-party ranking APIs to reproduce at inference time. Because
there's no URL text to run our own feature extraction on, it cannot be
merged into this project's lexical-feature model without either
fabricating data or silently zero-filling columns, which would quietly
degrade the model. It is instead supported by a SEPARATE, clearly-labeled
script: ml/train_url_model_legacy.py — see that file's docstring.

Also handled here, for the conversation and QR code detectors:

4. BothBosu/Scammer-Conversation (Hugging Face)
   -> a CSV with "conversation" (full multi-turn text, "Person A: ... Person
      B: ...") and "label" (1 = scam, 0 = normal) columns. Used by
      ml/train_conversation_model.py.

5. samahsadiq/benign-and-malicious-qr-codes (Kaggle)
   -> NOT a CSV — ~200,000 QR code *images* under benign/ and malicious/
      subfolders, encoding real URLs. `load_qr_code_image_dataset()`
      decodes each image back to its URL (via utils/qr_utils.py, the same
      decoder the live QRCodeDetector uses) and returns a url/label
      DataFrame in the same shape as the other URL loaders above, so the
      exact same feature pipeline (utils/url_features.py) trains on it.
      Used by ml/train_qr_url_model.py.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.url_features import extract_url_features, FEATURE_NAMES  # noqa: E402
from utils.qr_utils import decode_qr_from_path  # noqa: E402

URL_COLUMN = "url"
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"


# ---------------------------------------------------------------------------
# URL datasets
# ---------------------------------------------------------------------------

def load_phiusiil_dataset(csv_path: Path) -> pd.DataFrame:
    """
    Load the PhiUSIIL Phishing URL Dataset.

    Expects (per the official UCI schema) at least:
        URL     -> raw URL string
        label   -> 1 = legitimate, 0 = phishing

    Returns a DataFrame with columns ["url", "label"] where label follows
    THIS PROJECT's convention: 1 = phishing, 0 = legitimate.
    """
    df = pd.read_csv(csv_path)

    # Column names are case-sensitive in the official release ("URL", "label"),
    # but accept common casing variants defensively.
    cols = {c.lower(): c for c in df.columns}
    url_col = cols.get("url")
    label_col = cols.get("label")
    if not url_col or not label_col:
        raise ValueError(
            f"{csv_path} doesn't look like PhiUSIIL — expected 'URL' and 'label' "
            f"columns. Found: {list(df.columns)}"
        )

    out = df[[url_col, label_col]].rename(columns={url_col: "url", label_col: "label"})
    out = out.dropna(subset=["url", "label"])
    # PhiUSIIL: 1 = legitimate, 0 = phishing -> flip to this project's
    # convention (1 = phishing, 0 = legitimate).
    out["label"] = out["label"].astype(int).apply(lambda v: 0 if v == 1 else 1)
    out = out.drop_duplicates(subset=["url"])
    return out.sample(frac=1, random_state=42).reset_index(drop=True)


def load_url_dataset(phishing_csv: Path, legitimate_csv: Path) -> pd.DataFrame:
    """Legacy two-file format: load and combine phishing + legitimate URL CSVs."""
    phishing_df = pd.read_csv(phishing_csv)
    legit_df = pd.read_csv(legitimate_csv)

    if URL_COLUMN not in phishing_df.columns or URL_COLUMN not in legit_df.columns:
        raise ValueError(
            f"Both CSVs must contain a '{URL_COLUMN}' column. "
            f"Found: {list(phishing_df.columns)} / {list(legit_df.columns)}"
        )

    phishing_df = phishing_df[[URL_COLUMN]].copy()
    phishing_df["label"] = 1

    legit_df = legit_df[[URL_COLUMN]].copy()
    legit_df["label"] = 0

    combined = pd.concat([phishing_df, legit_df], ignore_index=True)
    combined = combined.dropna(subset=[URL_COLUMN]).drop_duplicates(subset=[URL_COLUMN])
    return combined.sample(frac=1, random_state=42).reset_index(drop=True)


def build_url_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Turn a DataFrame with a `url` column into a numeric feature matrix."""
    records = [extract_url_features(u) for u in df[URL_COLUMN].astype(str)]
    feature_df = pd.DataFrame.from_records(records, columns=FEATURE_NAMES)
    return feature_df


# ---------------------------------------------------------------------------
# Text datasets
# ---------------------------------------------------------------------------

def load_sms_spam_dataset(csv_path: Path) -> pd.DataFrame:
    """
    Load the UCI SMS Spam Collection.

    Auto-detects two shapes:
      - the common Kaggle/UCI release: columns "v1" (ham/spam), "v2" (text),
        usually latin-1 / ISO-8859-1 encoded, with extra blank "Unnamed: N"
        columns to discard.
      - a plain "text"/"label" CSV (e.g. if you've already relabeled it).

    Returns a DataFrame with columns ["text", "label"] where
    label = 1 (spam/scam), 0 (ham/legitimate).
    """
    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="latin-1")

    cols_lower = {c.lower(): c for c in df.columns}

    if "v1" in cols_lower and "v2" in cols_lower:
        label_col, text_col = cols_lower["v1"], cols_lower["v2"]
        out = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
        out["label"] = out["label"].astype(str).str.strip().str.lower().map(
            {"spam": 1, "ham": 0}
        )
    elif TEXT_COLUMN in cols_lower and LABEL_COLUMN in cols_lower:
        out = df[[cols_lower[TEXT_COLUMN], cols_lower[LABEL_COLUMN]]].rename(
            columns={cols_lower[TEXT_COLUMN]: "text", cols_lower[LABEL_COLUMN]: "label"}
        )
        # Allow string ham/spam labels here too
        if out["label"].dtype == object:
            out["label"] = out["label"].astype(str).str.strip().str.lower().map(
                {"spam": 1, "ham": 0, "1": 1, "0": 0}
            )
    else:
        raise ValueError(
            f"{csv_path} doesn't look like the SMS Spam Collection or a "
            f"text/label CSV. Found columns: {list(df.columns)}"
        )

    out = out.dropna(subset=["text", "label"])
    out["label"] = out["label"].astype(int)
    out = out.drop_duplicates(subset=["text"])
    return out.sample(frac=1, random_state=42).reset_index(drop=True)


def load_text_dataset(csv_path: Path) -> pd.DataFrame:
    """Generic loader: expects columns text, label (kept for backward compat)."""
    df = pd.read_csv(csv_path)
    missing = {TEXT_COLUMN, LABEL_COLUMN} - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset {csv_path} is missing required column(s): {missing}. "
            f"Found: {list(df.columns)}"
        )
    df = df.dropna(subset=[TEXT_COLUMN, LABEL_COLUMN]).drop_duplicates(subset=[TEXT_COLUMN])
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def load_scammer_conversation_dataset(csv_path: Path) -> pd.DataFrame:
    """
    Load BothBosu/Scammer-Conversation (Hugging Face).

    Expects columns "conversation" (full multi-turn thread text) and
    "label" (1 = scam, 0 = normal conversation).

    Returns a DataFrame with columns ["text", "label"] — renamed to match
    this project's generic text/label convention, same as the other text
    loaders above.
    """
    df = pd.read_csv(csv_path)
    cols_lower = {c.lower(): c for c in df.columns}
    convo_col = cols_lower.get("conversation")
    label_col = cols_lower.get("label")
    if not convo_col or not label_col:
        raise ValueError(
            f"{csv_path} doesn't look like BothBosu/Scammer-Conversation — "
            f"expected 'conversation' and 'label' columns. Found: {list(df.columns)}"
        )

    out = df[[convo_col, label_col]].rename(columns={convo_col: "text", label_col: "label"})
    out = out.dropna(subset=["text", "label"])
    out["label"] = out["label"].astype(int)
    out = out.drop_duplicates(subset=["text"])
    return out.sample(frac=1, random_state=42).reset_index(drop=True)


# ---------------------------------------------------------------------------
# QR code image dataset (decoded back to URLs)
# ---------------------------------------------------------------------------

def load_qr_code_image_dataset(qr_root_dir: Path, limit: int = None, progress_every: int = 2000) -> pd.DataFrame:
    """
    Load samahsadiq/benign-and-malicious-qr-codes (Kaggle).

    Expects `qr_root_dir` to contain two subfolders of QR code image files:
        benign/      -> QR codes encoding legitimate URLs
        malicious/   -> QR codes encoding phishing/malicious URLs

    Each image is decoded back to its URL payload (same decoder the live
    QRCodeDetector uses, via utils/qr_utils.py) so the exact same lexical
    feature pipeline as the main URL model can train on it. Images that
    fail to decode (corrupt file, unreadable QR) are skipped and counted.

    `limit` caps the number of images read per class — useful since the
    full dataset is ~200,000 images and decoding is the slow step; omit
    for the full dataset.

    Returns a DataFrame with columns ["url", "label"] (1 = malicious,
    0 = benign), same shape as the other URL loaders above.
    """
    qr_root_dir = Path(qr_root_dir)
    class_dirs = {"malicious": 1, "benign": 0}
    rows = []
    skipped = 0
    processed = 0

    for folder_name, label in class_dirs.items():
        folder = qr_root_dir / folder_name
        if not folder.exists():
            raise FileNotFoundError(
                f"Expected subfolder not found: {folder}. "
                f"{qr_root_dir} should contain 'benign/' and 'malicious/' subfolders "
                "of QR code images (samahsadiq/benign-and-malicious-qr-codes layout)."
            )
        image_paths = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".gif")
        )
        if limit:
            image_paths = image_paths[:limit]

        for img_path in image_paths:
            decoded = decode_qr_from_path(img_path)
            processed += 1
            if processed % progress_every == 0:
                print(f"  ...decoded {processed} images ({skipped} unreadable so far)")
            if not decoded:
                skipped += 1
                continue
            rows.append({"url": decoded[0], "label": label})

    print(f"QR image decode complete: {len(rows)} usable, {skipped} skipped (unreadable/no QR found)")

    df = pd.DataFrame(rows, columns=["url", "label"])
    df = df.dropna(subset=["url"]).drop_duplicates(subset=["url"])
    return df.sample(frac=1, random_state=42).reset_index(drop=True)
