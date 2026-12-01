"""Video helpers: reading frames, tracking + cropping the face, writing face-only videos."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .face_detector import FaceDetector


@dataclass
class FaceExtractionResult:
    frames: list = field(default_factory=list)   # RGB uint8 (S, S, 3)
    fps: float = 25.0
    total_frames: int = 0
    frames_read: int = 0
    detections: int = 0                          # frames where detector found a face

    @property
    def face_ratio(self) -> float:
        return self.detections / max(1, self.frames_read)


def video_info(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 25.0,
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    info["duration_sec"] = info["frame_count"] / info["fps"] if info["fps"] else 0
    return info


def square_crop(frame: np.ndarray, box, margin: float, size: int) -> np.ndarray:
    """Crop a square around `box` (x, y, w, h) enlarged by `margin`, pad at borders, resize."""
    x, y, w, h = box[:4]
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * (1 + margin)
    x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x2, y2 = int(round(cx + side / 2)), int(round(cy + side / 2))
    H, W = frame.shape[:2]
    pad = max(0, -x1, -y1, x2 - W, y2 - H)
    if pad:
        frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        x1, y1, x2, y2 = x1 + pad, y1 + pad, x2 + pad, y2 + pad
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def _center(b):
    return b[0] + b[2] / 2, b[1] + b[3] / 2


def _pick_face(faces, prev_box):
    """Keep tracking the same person: nearest face to previous box, else the largest."""
    if not faces:
        return None
    if prev_box is None:
        return max(faces, key=lambda b: b[2] * b[3])
    pcx, pcy = _center(prev_box)
    return min(faces, key=lambda b: (_center(b)[0] - pcx) ** 2 + (_center(b)[1] - pcy) ** 2)


def extract_face_frames(video_path: str | Path, detector: FaceDetector, frame_size: int = 224,
                        max_frames: int = 100, stride: int = 1, margin: float = 0.3,
                        detect_every: int = 1, max_missing: int = 5, smooth: float = 0.6,
                        max_read: int | None = None) -> FaceExtractionResult:
    """Read a video and return consecutive face crops (RGB) of the main face.

    - The detector runs every `detect_every` kept frames; boxes are EMA-smoothed
      so the crop does not jitter (jitter would look like a fake artefact to the LSTM).
    - If the face is lost for more than `max_missing` frames the track is reset.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    res = FaceExtractionResult(fps=cap.get(cv2.CAP_PROP_FPS) or 25.0,
                               total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    box, missing, idx, kept = None, 0, -1, 0
    while len(res.frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if max_read and idx >= max_read:
            break
        if idx % stride:
            continue
        res.frames_read += 1
        if kept % detect_every == 0 or box is None:
            face = _pick_face(detector.detect(frame), box)
            if face is not None:
                res.detections += 1
                missing = 0
                if box is None:
                    box = np.array(face[:4], dtype=np.float32)
                else:
                    box = smooth * box + (1 - smooth) * np.array(face[:4], dtype=np.float32)
            else:
                missing += 1
                if missing > max_missing:
                    box = None
        kept += 1
        if box is None:
            continue
        crop = square_crop(frame, box, margin, frame_size)
        res.frames.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    cap.release()
    return res


def write_video(frames_rgb: list[np.ndarray], path: str | Path, fps: float = 25.0) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_rgb[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames_rgb:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()


def read_video_frames(path: str | Path, max_frames: int | None = None) -> np.ndarray:
    """Read all frames of a (face-only) video as RGB uint8 array (T, H, W, 3)."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok or (max_frames and len(frames) >= max_frames):
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise IOError(f"No frames in {path}")
    return np.stack(frames)


def window_indices(n_frames: int, seq_len: int, train: bool = False) -> list[int]:
    """Indices of a contiguous window of `seq_len` frames.

    train=True  -> random start (temporal augmentation)
    train=False -> centred window
    Short clips are padded by looping.
    """
    if n_frames >= seq_len:
        start = random.randint(0, n_frames - seq_len) if train else (n_frames - seq_len) // 2
        return list(range(start, start + seq_len))
    return [i % n_frames for i in range(seq_len)]


def spread_windows(n_frames: int, seq_len: int, num_windows: int) -> list[list[int]]:
    """`num_windows` contiguous windows spread evenly across the clip (for inference)."""
    if n_frames <= seq_len or num_windows <= 1:
        return [window_indices(n_frames, seq_len)]
    starts = np.linspace(0, n_frames - seq_len, num_windows).round().astype(int)
    return [list(range(s, s + seq_len)) for s in dict.fromkeys(starts.tolist())]
