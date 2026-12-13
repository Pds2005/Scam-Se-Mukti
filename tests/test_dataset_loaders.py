"""
Tests for the new dataset loaders in ml/feature_engineering.py:
  - load_scammer_conversation_dataset (BothBosu/Scammer-Conversation schema)
  - load_qr_code_image_dataset (samahsadiq/benign-and-malicious-qr-codes schema)

The QR test generates real QR code images on the fly (via OpenCV, same as
tests/test_qr_code_detector.py) so the loader is exercised against actual
decodable images, not mocked data.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pytest

cv2 = pytest.importorskip("cv2")

from ml.feature_engineering import (
    load_scammer_conversation_dataset,
    load_qr_code_image_dataset,
    build_url_feature_matrix,
)


def _make_qr_png(path, text):
    encoder = cv2.QRCodeEncoder.create()
    img = encoder.encode(text)
    cv2.imwrite(str(path), img)


@pytest.fixture
def qr_dataset_dir(tmp_path):
    benign_dir = tmp_path / "benign"
    malicious_dir = tmp_path / "malicious"
    benign_dir.mkdir()
    malicious_dir.mkdir()

    _make_qr_png(benign_dir / "b0.png", "https://www.wikipedia.org")
    _make_qr_png(benign_dir / "b1.png", "https://www.python.org")
    _make_qr_png(malicious_dir / "m0.png", "http://192.168.1.50/login-verify")
    _make_qr_png(malicious_dir / "m1.png", "http://bit.ly/secure-update-account")

    return tmp_path


@pytest.fixture
def conversation_csv(tmp_path):
    path = tmp_path / "scammer_conversations.csv"
    path.write_text(
        "conversation,label\n"
        '"Person A: Hello, calling from the bank, need to verify your account. '
        'Person B: Can you specify why?",1\n'
        '"Person A: Hi, how was your weekend? Person B: Great, visited family.",0\n'
    )
    return path


def test_load_qr_code_image_dataset_decodes_real_images(qr_dataset_dir):
    df = load_qr_code_image_dataset(qr_dataset_dir)
    assert len(df) == 4
    assert set(df["label"].unique()) == {0, 1}
    assert df[df["label"] == 1]["url"].str.contains("192.168.1.50|bit.ly").all()
    assert df[df["label"] == 0]["url"].str.contains("wikipedia|python").all()


def test_load_qr_code_image_dataset_respects_limit(qr_dataset_dir):
    df = load_qr_code_image_dataset(qr_dataset_dir, limit=1)
    # limit applies per-class, so 1 benign + 1 malicious = 2 rows max
    assert len(df) <= 2


def test_load_qr_code_image_dataset_missing_subfolder_raises(tmp_path):
    (tmp_path / "benign").mkdir()
    # no "malicious" subfolder
    with pytest.raises(FileNotFoundError):
        load_qr_code_image_dataset(tmp_path)


def test_qr_dataset_feeds_feature_matrix(qr_dataset_dir):
    df = load_qr_code_image_dataset(qr_dataset_dir)
    X = build_url_feature_matrix(df)
    assert X.shape[0] == len(df)
    from utils.url_features import FEATURE_NAMES
    assert X.shape[1] == len(FEATURE_NAMES)


def test_load_scammer_conversation_dataset(conversation_csv):
    df = load_scammer_conversation_dataset(conversation_csv)
    assert len(df) == 2
    assert set(df.columns) == {"text", "label"}
    assert set(df["label"].unique()) == {0, 1}


def test_load_scammer_conversation_dataset_wrong_schema_raises(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("foo,bar\n1,2\n")
    with pytest.raises(ValueError):
        load_scammer_conversation_dataset(bad_csv)
