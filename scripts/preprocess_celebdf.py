"""Stage 0 - Preprocess Celeb-DF v2: extract face-only videos (224x224).

For every video in Celeb-real / YouTube-real (REAL) and Celeb-synthesis (FAKE):
  1. read frames,
  2. detect + track the main face (YuNet, Haar fallback),
  3. crop a square face region with margin, resize to 224x224,
  4. write a face-only .mp4 to data/processed/face_videos/<category>/<name>.mp4.

A log (data/processed/preprocess_log.csv) is written and Global.csv is built at the end.
The script is resumable: already-processed videos are skipped.

Usage:
  python scripts/preprocess_celebdf.py                 # everything (takes a few hours)
  python scripts/preprocess_celebdf.py --limit 50      # quick test: 50 videos per category
  python scripts/preprocess_celebdf.py --workers 8
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
from multiprocessing import Pool
from pathlib import Path

from _common import ROOT, rel, tqdm  # noqa: F401
from deepfake.config import load_config

log = logging.getLogger("preprocess")

CATEGORIES = {"Celeb-real": "REAL", "YouTube-real": "REAL", "Celeb-synthesis": "FAKE"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}

_detector = None
_cfg = None


def find_videos(raw_root: Path, limit: int | None = None) -> list[tuple[Path, str]]:
    found: dict[str, list[Path]] = {c: [] for c in CATEGORIES}
    for dirpath, _dirs, files in os.walk(raw_root):
        cat = Path(dirpath).name
        if cat in CATEGORIES:
            found[cat].extend(sorted(Path(dirpath) / f for f in files
                                     if Path(f).suffix.lower() in VIDEO_EXT))
    out = []
    for cat, vids in found.items():
        vids = sorted(set(vids))
        if limit:
            vids = vids[:limit]
        log.info("%-16s %5d videos", cat, len(vids))
        out.extend((v, cat) for v in vids)
    return out


def _init_worker(cfg_dict):
    global _detector, _cfg
    import cv2
    cv2.setNumThreads(1)
    from deepfake.config import _wrap
    from deepfake.face_detector import FaceDetector
    _cfg = _wrap(cfg_dict)
    _detector = FaceDetector(_cfg.preprocessing.detector)


def process_one(job):
    from deepfake.video_utils import extract_face_frames, write_video
    src, cat, out_path = job
    p = _cfg.preprocessing
    row = {"source_path": rel(src), "face_path": rel(out_path), "category": cat,
           "label": CATEGORIES[cat], "num_frames": 0, "face_ratio": 0.0, "status": "ok"}
    try:
        res = extract_face_frames(src, _detector, frame_size=p.frame_size, max_frames=p.max_frames,
                                  stride=p.frame_stride, margin=p.face_margin,
                                  detect_every=p.detect_every)
        row["num_frames"] = len(res.frames)
        row["face_ratio"] = round(res.face_ratio, 3)
        if len(res.frames) < p.min_face_frames:
            row["status"] = "too_few_faces"
        else:
            write_video(res.frames, out_path, fps=res.fps)
    except Exception as exc:  # corrupted video etc.
        row["status"] = f"error: {exc}"
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="max videos per category (for quick experiments)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--no-metadata", action="store_true", help="do not build Global.csv afterwards")
    args = ap.parse_args()

    cfg = load_config()
    raw_root, out_root = cfg.path("raw_celebdf"), cfg.path("faces_videos")
    if not raw_root.exists():
        raise SystemExit(f"Celeb-DF not found at {raw_root}. Run scripts/download_datasets.py first.")
    log_path = out_root.parent / "preprocess_log.csv"
    out_root.mkdir(parents=True, exist_ok=True)

    previous = {}
    if log_path.exists():
        with open(log_path, newline="") as fh:
            previous = {r["source_path"]: r for r in csv.DictReader(fh)}

    jobs, rows = [], []
    for src, cat in find_videos(raw_root, args.limit):
        out = out_root / cat / (src.stem + ".mp4")
        prev = previous.get(rel(src))
        if prev and (prev["status"] != "ok" or out.exists()):
            rows.append(prev)                       # already done
        else:
            jobs.append((src, cat, out))
    log.info("%d to process, %d already done, detector=%s, workers=%d",
             len(jobs), len(rows), cfg.preprocessing.detector, args.workers)

    if jobs:
        # make sure YuNet weights are downloaded once before forking workers
        from deepfake.face_detector import FaceDetector
        log.info("Face detector backend: %s", FaceDetector(cfg.preprocessing.detector).backend)
        with Pool(args.workers, initializer=_init_worker, initargs=(cfg.to_dict(),)) as pool:
            for i, row in enumerate(tqdm(pool.imap_unordered(process_one, jobs, chunksize=2),
                                         total=len(jobs), desc="videos")):
                rows.append(row)
                if i % 200 == 0:
                    _write_log(log_path, rows)
    _write_log(log_path, rows)

    ok = sum(r["status"] == "ok" for r in rows)
    log.info("Finished: %d ok / %d total. Log: %s", ok, len(rows), log_path)
    if not args.no_metadata:
        from build_metadata import build
        build(cfg)


def _write_log(path: Path, rows: list[dict]):
    fields = ["source_path", "face_path", "category", "label", "num_frames", "face_ratio", "status"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
