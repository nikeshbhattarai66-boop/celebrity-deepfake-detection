"""Face detection.

Primary detector : OpenCV YuNet (small ONNX CNN, fast & accurate, ships with
                   OpenCV >= 4.8 as cv2.FaceDetectorYN). The 230 KB weight file
                   is downloaded once into `weights/`.
Fallback         : Haar cascade bundled with opencv-python (no download).

Both return boxes as (x, y, w, h, score) in pixel coordinates.
"""
from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .config import PROJECT_ROOT

log = logging.getLogger(__name__)

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_PATH = PROJECT_ROOT / "weights" / "face_detection_yunet_2023mar.onnx"


def ensure_yunet_weights(path: Path = YUNET_PATH) -> Path | None:
    if path.exists() and path.stat().st_size > 10_000:
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Downloading YuNet face detector weights -> %s", path)
        urllib.request.urlretrieve(YUNET_URL, path)
        return path
    except Exception as exc:  # network blocked etc.
        log.warning("Could not download YuNet weights (%s); using Haar cascade.", exc)
        return None


class FaceDetector:
    """Detects faces in BGR images. `detect` returns a list of (x, y, w, h, score)."""

    def __init__(self, backend: str = "auto", score_threshold: float = 0.6,
                 max_side: int = 640):
        self.max_side = max_side
        self.score_threshold = score_threshold
        self.backend = None
        self._yunet = None
        self._haar = None

        if backend in ("auto", "yunet") and hasattr(cv2, "FaceDetectorYN"):
            weights = ensure_yunet_weights()
            if weights is not None:
                try:
                    self._yunet = cv2.FaceDetectorYN.create(
                        str(weights), "", (320, 320), score_threshold, 0.3, 50)
                    self.backend = "yunet"
                except cv2.error as exc:
                    log.warning("YuNet init failed (%s); falling back to Haar.", exc)
        if self.backend is None:
            if backend == "yunet":
                log.warning("YuNet requested but unavailable; using Haar cascade.")
            cascade = Path(getattr(getattr(cv2, "data", None), "haarcascades", "")) / \
                "haarcascade_frontalface_default.xml"
            self._haar = cv2.CascadeClassifier(str(cascade)) if cascade.exists() else None
            if self._haar is None or self._haar.empty():
                raise RuntimeError(
                    "No face detector available: YuNet weights could not be downloaded and the Haar "
                    f"cascade was not found at {cascade}. Install `opencv-python>=4.9,<5` or download "
                    f"{YUNET_URL} into {YUNET_PATH}.")
            self.backend = "haar"

    # ------------------------------------------------------------------
    def detect(self, image_bgr: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        h, w = image_bgr.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        img = cv2.resize(image_bgr, (int(w * scale), int(h * scale))) if scale < 1 else image_bgr

        if self.backend == "yunet":
            ih, iw = img.shape[:2]
            self._yunet.setInputSize((iw, ih))
            _, faces = self._yunet.detect(img)
            boxes = [] if faces is None else [
                (f[0], f[1], f[2], f[3], float(f[14])) for f in faces]
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            found = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                                minSize=(40, 40))
            boxes = [(x, y, bw, bh, 1.0) for (x, y, bw, bh) in found]

        return [(x / scale, y / scale, bw / scale, bh / scale, s) for x, y, bw, bh, s in boxes
                if bw > 0 and bh > 0]

    def largest_face(self, image_bgr: np.ndarray):
        faces = self.detect(image_bgr)
        if not faces:
            return None
        return max(faces, key=lambda b: b[2] * b[3])
