"""PyTorch datasets.

VideoSequenceDataset : face-only videos -> (T, 3, 224, 224) tensor + label  (main model)
FrameDataset         : single face frames from videos + CelebA images       (stage-1 pretraining)
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .config import PROJECT_ROOT
from .video_utils import read_video_frames, window_indices

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(frames: np.ndarray, size: int = 224) -> torch.Tensor:
    """RGB uint8 (T, H, W, 3) -> normalised float tensor (T, 3, size, size)."""
    if frames.shape[1] != size or frames.shape[2] != size:
        frames = np.stack([cv2.resize(f, (size, size)) for f in frames])
    t = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float() / 255.0
    return (t - IMAGENET_MEAN) / IMAGENET_STD


def augment_sequence(frames: np.ndarray) -> np.ndarray:
    """Augmentations applied identically to every frame so temporal cues are preserved."""
    out = frames.astype(np.float32)
    if random.random() < 0.5:
        out = out[:, :, ::-1, :]                          # horizontal flip
    if random.random() < 0.8:                             # brightness / contrast
        alpha = random.uniform(0.8, 1.2)
        beta = random.uniform(-20, 20)
        out = out * alpha + beta
    out = np.clip(out, 0, 255).astype(np.uint8)
    if random.random() < 0.3:                             # JPEG re-compression
        q = random.randint(50, 95)
        out = np.stack([
            cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_UNCHANGED)
            for f in out])
    if random.random() < 0.2:                             # mild blur
        out = np.stack([cv2.GaussianBlur(f, (3, 3), 0) for f in out])
    return out


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


class VideoSequenceDataset(Dataset):
    """Rows of Global.csv with a `face_path` and `label_id` (0 = REAL, 1 = FAKE)."""

    def __init__(self, df: pd.DataFrame, seq_len: int = 20, train: bool = False,
                 frame_size: int = 224):
        self.df = df.reset_index(drop=True)
        self.seq_len = seq_len
        self.train = train
        self.frame_size = frame_size
        self._cache_len: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.df)

    def labels(self) -> list[int]:
        return self.df["label_id"].astype(int).tolist()

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        frames = read_video_frames(resolve(row["face_path"]))
        idx = window_indices(len(frames), self.seq_len, train=self.train)
        clip = frames[idx]
        if self.train:
            clip = augment_sequence(clip)
        return to_tensor(clip, self.frame_size), torch.tensor(int(row["label_id"]), dtype=torch.long)


class FrameDataset(Dataset):
    """Single-frame samples for frame-level pretraining of the ResNeXt backbone.

    items: list of dicts {"path": str, "label_id": int, "kind": "video" | "image"}
    For videos a random frame is drawn on every access.
    """

    def __init__(self, items: list[dict], train: bool = True, frame_size: int = 224):
        self.items = items
        self.train = train
        self.frame_size = frame_size

    def __len__(self) -> int:
        return len(self.items)

    def labels(self) -> list[int]:
        return [int(it["label_id"]) for it in self.items]

    def _load(self, it) -> np.ndarray:
        path = resolve(it["path"])
        if it["kind"] == "image":
            img = cv2.imread(str(path))
            if img is None:
                raise IOError(f"Cannot read {path}")
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, random.randrange(n) if self.train else n // 2)
        ok, f = cap.read()
        cap.release()
        if not ok:  # seeking failed on some codecs -> fall back to the first frame
            return read_video_frames(path, max_frames=1)[0]
        return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)

    def __getitem__(self, i: int):
        it = self.items[i]
        img = cv2.resize(self._load(it), (self.frame_size, self.frame_size))[None]
        if self.train:
            img = augment_sequence(img)
        return to_tensor(img, self.frame_size)[0], torch.tensor(int(it["label_id"]), dtype=torch.long)


def balanced_sampler(labels: list[int]) -> WeightedRandomSampler:
    """Oversample the minority class so each batch is roughly 50/50 REAL/FAKE."""
    labels_t = torch.tensor(labels)
    counts = torch.bincount(labels_t, minlength=2).float().clamp(min=1)
    weights = (1.0 / counts)[labels_t]
    return WeightedRandomSampler(weights.double(), num_samples=len(labels), replacement=True)
