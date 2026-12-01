"""Prepare CelebA images as extra REAL celebrity faces (used in stage-1 frame pretraining).

Why CelebA?  Celeb-DF v2 has ~890 real videos vs ~5,600 fake ones. CelebA adds >200k
real celebrity faces (10k identities), which helps the ResNeXt backbone learn what
natural skin texture, lighting and facial geometry look like before it is fine-tuned on videos.

Each image is face-cropped with the same detector/margin as the videos and saved at 224x224.
A CSV (data/celeba_frames.csv) lists path, label (REAL) and split (official CelebA partition).

Usage:
  python scripts/preprocess_celeba.py               # celeba_max_images from config (20,000)
  python scripts/preprocess_celeba.py --max 5000
  python scripts/preprocess_celeba.py --max 0       # all 202,599 images
"""
from __future__ import annotations

import argparse
import logging
import os
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from _common import ROOT, rel, tqdm  # noqa: F401
from deepfake.config import load_config

log = logging.getLogger("celeba")
PARTITION = {0: "train", 1: "val", 2: "test"}
_det = None
_cfg = None


def _init(cfg_dict):
    global _det, _cfg
    import cv2
    cv2.setNumThreads(1)
    from deepfake.config import _wrap
    from deepfake.face_detector import FaceDetector
    _cfg = _wrap(cfg_dict)
    _det = FaceDetector(_cfg.preprocessing.detector)


def _process(job):
    import cv2
    from deepfake.video_utils import square_crop
    src, dst = job
    if dst.exists():
        return True
    img = cv2.imread(str(src))
    if img is None:
        return False
    face = _det.largest_face(img)
    if face is None:  # CelebA is aligned: the face sits roughly in the centre
        h, w = img.shape[:2]
        face = (w * 0.2, h * 0.25, w * 0.6, h * 0.6)
    p = _cfg.preprocessing
    crop = square_crop(img, face, p.face_margin, p.frame_size)
    dst.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(dst), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max", type=int, default=None, help="max images (0 = all)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    cfg = load_config()
    raw, out = cfg.path("raw_celeba"), cfg.path("celeba_faces")
    max_n = cfg.preprocessing.celeba_max_images if args.max is None else args.max
    if not raw.exists():
        raise SystemExit(f"CelebA not found at {raw}. Run scripts/download_datasets.py --only celeba")

    images, partition_csv = [], None
    for dirpath, _d, files in os.walk(raw):
        for f in files:
            if f.lower().endswith(".jpg"):
                images.append(Path(dirpath) / f)
            elif f == "list_eval_partition.csv":
                partition_csv = Path(dirpath) / f
    images = sorted(images)
    if max_n:
        images = images[:max_n]
    log.info("CelebA: %d images selected", len(images))

    parts = {}
    if partition_csv:
        pdf = pd.read_csv(partition_csv)
        parts = dict(zip(pdf.iloc[:, 0], pdf.iloc[:, 1]))

    jobs = [(p, out / p.name) for p in images]
    with Pool(args.workers, initializer=_init, initargs=(cfg.to_dict(),)) as pool:
        ok = list(tqdm(pool.imap(_process, jobs, chunksize=64), total=len(jobs), desc="celeba"))

    rows = [{"path": rel(dst), "label": "REAL", "label_id": 0,
             "split": PARTITION.get(parts.get(src.name, 0), "train"), "kind": "image"}
            for (src, dst), good in zip(jobs, ok) if good]
    pd.DataFrame(rows).to_csv(cfg.path("celeba_csv"), index=False)
    log.info("Wrote %s (%d faces)", cfg.path("celeba_csv"), len(rows))


if __name__ == "__main__":
    main()
