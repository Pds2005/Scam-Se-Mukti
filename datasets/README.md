# Datasets

> **Bundled files are SYNTHETIC samples** (made by `generate_sample_data.py`) so everything runs offline.
> For real accuracy run `python run.py setup --real` from the project root — it downloads the real
> SMS Spam + PhiUSIIL datasets automatically and keeps your sample files in `datasets/sample/`.
> The sections below describe the exact filenames/formats if you want to place real files by hand.

This project is wired up for five specific public datasets. Download them
and drop them in this folder with the filenames below — the training
scripts auto-detect them by filename/column shape.

## 1. PhiUSIIL Phishing URL Dataset → trains the URL model

- **Download:** https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
  (also mirrored on Kaggle: `ndarvind/phiusiil-phishing-url-dataset`)
- **Save as:** `datasets/PhiUSIIL_Phishing_URL_Dataset.csv`
- **Schema used:** `URL` (raw URL string), `label` (UCI convention: **1 = legitimate,
  0 = phishing** — the loader automatically flips this to this project's own
  convention of 1 = phishing, 0 = legitimate, so you don't need to touch it)
- 235,795 URLs (134,850 legitimate / 100,945 phishing)
- Train with:
  ```bash
  python ml/train_url_model.py
  ```

## 2. UCI SMS Spam Collection → trains the message/text model

- **Download:** https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
- **Save as:** `datasets/spam.csv`
- **Schema used:** `v1` (`ham`/`spam`), `v2` (message text), latin-1/ISO-8859-1
  encoded, plus some blank `Unnamed: N` columns (ignored automatically)
- 5,574 SMS messages
- Train with:
  ```bash
  python ml/train_text_model.py
  ```

## 3. UCI "Phishing Websites" Dataset (classic 30-feature set) → experimental, separate model

- **Download:** https://archive.ics.uci.edu/dataset/327/phishing+websites
- **Save as:** `datasets/phishing_websites_uci.csv`
- **Important limitation:** this dataset does **not** include the raw URL
  string — only 30 already-computed categorical features (`having_IP_Address`,
  bucketed `URL_Length`, `SSLfinal_State`, `web_traffic`, `Page_Rank`,
  `Google_Index`, etc.), several of which require live page scraping, WHOIS,
  or third-party ranking APIs this project doesn't implement. Because there's
  no URL text to recompute this app's lexical features from, it **cannot be
  merged** into the main `phishing_url_model.pkl` pipeline — doing so would
  mean silently zero-filling columns and quietly degrading that model.
- Instead it has its own standalone script that trains directly on the
  dataset's native features, for experimentation/comparison only:
  ```bash
  python ml/train_url_model_legacy.py
  ```
  This produces `models/phishing_url_model_legacy.pkl`, which is **not**
  loaded by the live app or `detectors/url_detector.py` — see that script's
  docstring for the full reasoning.

## 4. BothBosu/Scammer-Conversation → trains the conversation scam model

- **Download:** https://huggingface.co/datasets/BothBosu/Scammer-Conversation
  (Files and versions tab has the CSV directly, or use the `datasets` library:
  `load_dataset("BothBosu/Scammer-Conversation")` then export to CSV)
- **Save as:** `datasets/scammer_conversations.csv`
- **Schema used:** `conversation` (full multi-turn thread, e.g. `"Person A:
  ... Person B: ..."`), `label` (1 = scam, 0 = normal conversation)
- 1,000 synthetically-generated conversations (bank/tech-support/lottery/tax
  impersonation scam calls interleaved with everyday small talk)
- Train with:
  ```bash
  python ml/train_conversation_model.py
  ```
- This trains a TF-IDF + LogisticRegression model on the whole conversation
  text, blended at inference time with the hand-written keyword/escalation
  heuristics in `detectors/conversation_detector.py` (not a replacement for
  them — the two catch different things). Note this particular dataset
  skews toward vishing/impersonation-call scams rather than slow-burn
  romance or pig-butchering conversations, so the keyword heuristics still
  carry more of the weight for those categories.

## 5. samahsadiq/benign-and-malicious-qr-codes → trains the QR-specific URL model

- **Download:** https://www.kaggle.com/datasets/samahsadiq/benign-and-malicious-qr-codes
- **Save as:** `datasets/qr_codes/` with the dataset's own `benign/` and
  `malicious/` subfolders of QR code images inside it (so you end up with
  `datasets/qr_codes/benign/*.png` and `datasets/qr_codes/malicious/*.png`)
- **Not a CSV** — ~200,000 QR code *images* encoding real URLs, split evenly
  benign/malicious
- Train with:
  ```bash
  python ml/train_qr_url_model.py              # full dataset (slow: decodes ~200k images)
  python ml/train_qr_url_model.py --limit 20000 # faster, fewer images per class
  ```
- Under the hood this decodes every image back to its URL (same decoder
  `detectors/qr_code_detector.py` uses, via `utils/qr_utils.py`, so training
  and inference decode identically), then trains the exact same
  RandomForest + lexical-feature pipeline as the main URL model — just on
  URLs specifically sourced from QR codes, which skew differently (heavier
  shortener/redirect usage) than typed/clicked URLs. Images that fail to
  decode are skipped and counted in the training log.
- Produces `models/qr_url_model.pkl`, which `detectors/qr_code_detector.py`
  automatically prefers over the general URL model for QR-decoded URLs once
  it exists.

## common_passwords.txt (optional)
Plain text, one password per line, lowercase. If present,
`detectors/password_checker.py` uses it instead of its small built-in list.
Good source: [SecLists](https://github.com/danielmiessler/SecLists)
`Passwords/Common-Credentials/`.

## After downloading
```bash
python ml/train_url_model.py          # trains on PhiUSIIL
python ml/train_text_model.py         # trains on SMS Spam Collection
python ml/train_conversation_model.py # trains on BothBosu/Scammer-Conversation
python ml/train_qr_url_model.py       # trains on the QR code image dataset
python ml/train_url_model_legacy.py   # optional, experimental only
python ml/evaluate_models.py --model all
```
The Flask app automatically picks up
every trained model the next time they start — no code changes needed. Any
detector without a trained model simply keeps using its rule-based
heuristic fallback, so it's fine to train these one at a time.
