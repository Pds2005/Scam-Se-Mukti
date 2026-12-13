"""
Shared QR code decoding helpers, used by BOTH:
  - detectors/qr_code_detector.py (live inference on an uploaded image)
  - ml/train_qr_url_model.py (recovering URLs from the training image dataset)

Keeping this in one place means training and inference decode QR codes
exactly the same way — important, since any decode drift between the two
would silently skew what the trained model actually sees at train time
versus what it's asked to score at inference time.
"""

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

_detector = None


def available() -> bool:
    return cv2 is not None


def _get_detector():
    global _detector
    if _detector is None and cv2 is not None:
        _detector = cv2.QRCodeDetector()
    return _detector


def ensure_min_resolution(img, min_dim: int = 300):
    """
    Small/tightly-cropped QR images can fail OpenCV's finder-pattern search.
    Upscale with nearest-neighbor (preserves sharp module edges) if the
    image is smaller than this.
    """
    h, w = img.shape[:2]
    if max(h, w) >= min_dim:
        return img
    scale = min_dim / max(h, w)
    new_size = (int(w * scale), int(h * scale))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_NEAREST)


def _try_decode(img) -> list:
    """One decode attempt on one image variant (multi-QR first, then single)."""
    det = _get_detector()
    try:
        ok, decoded_info, _, _ = det.detectAndDecodeMulti(img)
        if ok:
            found = [d for d in decoded_info if d]
            if found:
                return found
    except Exception:
        pass
    try:
        data, _, _ = det.detectAndDecode(img)
        return [data] if data else []
    except Exception:
        return []


def _variants(img):
    """
    Fallback preprocessing for photos/screenshots the plain decode misses. Only used when the
    first attempt fails, so clean images (and training speed) are unaffected.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    pad = max(20, int(0.15 * max(gray.shape[:2])))
    # 1) quiet zone: tightly cropped QR codes lose their white border
    yield cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    # 2) upscale (small / low-res photos)
    yield cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    # 3) contrast + threshold (uneven lighting, glare)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield cv2.copyMakeBorder(otsu, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    yield cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 31, 10)
    # 4) sharpen (slightly blurry phone photo)
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    yield cv2.addWeighted(gray, 1.8, blur, -0.8, 0)
    # 5) downscale (huge phone photos: finder patterns too large for the detector)
    if max(gray.shape[:2]) > 1600:
        yield cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def decode_qr_from_array(img) -> list:
    """Decode all QR codes found in an already-loaded OpenCV image (BGR array)."""
    if cv2 is None or img is None:
        return []

    img = ensure_min_resolution(img)
    found = _try_decode(img)
    if found:
        return found

    for variant in _variants(img):
        found = _try_decode(variant)
        if found:
            return found
    return []


def decode_qr_from_bytes(image_bytes: bytes) -> list:
    """Decode all QR codes found in raw image file bytes (e.g. an upload)."""
    if cv2 is None or not image_bytes:
        return []
    img_array = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        return []
    return decode_qr_from_array(img)


def decode_qr_from_path(file_path) -> list:
    """Decode all QR codes found in an image file on disk."""
    if cv2 is None:
        return []
    img = cv2.imread(str(file_path))
    if img is None:
        return []
    return decode_qr_from_array(img)
