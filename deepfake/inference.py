"""End-to-end inference: raw video file -> REAL / FAKE with confidence.

Pipeline (matches the poster flowchart):
  User video -> preprocessing (split frames, face-only crops 224x224) -> data loader
  -> ResNeXt CNN -> LSTM -> prediction + confidence (>= threshold accepted,
  below threshold flagged as "uncertain - needs human review").
"""
from __future__ import annotations

import base64
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import LABELS
from .config import get_device, load_config
from .dataset import to_tensor
from .face_detector import FaceDetector
from .model import DeepfakeDetector, load_detector
from .video_utils import extract_face_frames, spread_windows, video_info

log = logging.getLogger(__name__)


class NoFaceError(ValueError):
    pass


def _thumb(frame_rgb: np.ndarray, size: int = 112) -> str:
    img = cv2.cvtColor(cv2.resize(frame_rgb, (size, size)), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


class Predictor:
    def __init__(self, checkpoint: str | Path | None = None, cfg=None, device: str | None = None,
                 allow_untrained: bool = False):
        self.cfg = cfg or load_config()
        self.device = get_device(device)
        self.detector = FaceDetector(self.cfg.preprocessing.detector)
        self.demo = False
        self.checkpoint_info: dict = {}
        ckpt_path = Path(checkpoint) if checkpoint else self.cfg.path("checkpoints") / "best_model.pt"

        if ckpt_path.exists():
            self.model, ckpt = load_detector(ckpt_path, self.device)
            self.seq_len = int(ckpt.get("sequence_length", self.cfg.training.sequence_length))
            self.checkpoint_info = {
                "path": str(ckpt_path), "epoch": ckpt.get("epoch"),
                "val_accuracy": ckpt.get("val_accuracy"), "val_auc": ckpt.get("val_auc"),
            }
        elif allow_untrained:
            log.warning("No checkpoint at %s - running UNTRAINED demo model.", ckpt_path)
            self.model = DeepfakeDetector(**{**self.cfg.model, "pretrained": False}).to(self.device).eval()
            self.seq_len = self.cfg.training.sequence_length
            self.demo = True
        else:
            raise FileNotFoundError(
                f"Model checkpoint not found: {ckpt_path}. Train it with `python scripts/train.py` "
                "or place best_model.pt in the checkpoints/ folder.")

    @torch.inference_mode()
    def predict(self, video_path: str | Path, num_windows: int | None = None,
                threshold: float | None = None, max_frames: int = 150) -> dict:
        t0 = time.time()
        p = self.cfg.preprocessing
        num_windows = num_windows or self.cfg.inference.num_windows
        threshold = threshold if threshold is not None else self.cfg.inference.confidence_threshold
        info = video_info(video_path)

        # sample a stride so the analysed frames span ~ the first 20 s at most
        stride = max(1, int(round(info["fps"] / 15))) if info["fps"] > 20 else 1
        res = extract_face_frames(video_path, self.detector, frame_size=p.frame_size,
                                  max_frames=max_frames, stride=stride, margin=p.face_margin,
                                  detect_every=max(1, p.detect_every))
        if len(res.frames) < 5:
            raise NoFaceError("No clear face was detected in the video. Please upload a video "
                              "where the person's face is visible.")
        frames = np.stack(res.frames)
        windows = spread_windows(len(frames), self.seq_len, num_windows)
        batch = torch.stack([to_tensor(frames[w], p.frame_size) for w in windows]).to(self.device)

        logits, frame_logits = self.model(batch, return_frame_logits=True)
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()        # (W, 2)
        frame_probs = torch.softmax(frame_logits.float(), dim=2)[..., 1].cpu().numpy()  # (W, T)

        mean = probs.mean(axis=0)
        label_id = int(mean.argmax())
        confidence = float(mean[label_id])

        # per-frame suspicion timeline (average overlapping windows)
        acc = np.zeros(len(frames)); cnt = np.zeros(len(frames))
        for w, fp in zip(windows, frame_probs):
            for idx, v in zip(w, fp):
                acc[idx] += v; cnt[idx] += 1
        timeline = [
            {"frame": int(i * stride), "time": round(i * stride / (info["fps"] or 25), 2),
             "fake_probability": round(float(acc[i] / cnt[i]), 4)}
            for i in range(len(frames)) if cnt[i]
        ]
        thumbs_idx = np.linspace(0, len(frames) - 1, min(6, len(frames))).astype(int)

        return {
            "label": LABELS[label_id],
            "label_id": label_id,
            "confidence": round(confidence, 4),
            "probabilities": {"real": round(float(mean[0]), 4), "fake": round(float(mean[1]), 4)},
            "threshold": threshold,
            "uncertain": confidence < threshold,
            "verdict": ("UNCERTAIN - needs human review" if confidence < threshold
                        else f"{LABELS[label_id]} video"),
            "windows": [{"start_frame": int(w[0] * stride), "fake_probability": round(float(pr[1]), 4)}
                        for w, pr in zip(windows, probs)],
            "timeline": timeline,
            "face_thumbnails": [_thumb(frames[i]) for i in thumbs_idx],
            "video": {**{k: (round(v, 2) if isinstance(v, float) else v) for k, v in info.items()}},
            "frames_analyzed": int(len(frames)),
            "face_detection_rate": round(res.face_ratio, 3),
            "sequence_length": self.seq_len,
            "detector": self.detector.backend,
            "device": str(self.device),
            "demo_mode": self.demo,
            "processing_time_sec": round(time.time() - t0, 2),
        }
