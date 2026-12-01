"""Build data/Global.csv - every usable video with its label, shuffled, plus a split column.

Columns:
  video_id, category, label (REAL/FAKE), label_id (0/1), num_frames,
  source_path (original Celeb-DF video), face_path (face-only video), split (train/val/test)

Split strategy:
  * test  : the official Celeb-DF v2 List_of_testing_videos.txt (518 videos) - so results are
            comparable with published papers. Falls back to a stratified 15% if the list is missing.
  * val   : stratified `split.val_ratio` of the remaining videos
  * train : the rest

Usage:  python scripts/build_metadata.py
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from _common import ROOT  # noqa: F401
from deepfake import LABEL_TO_ID
from deepfake.config import load_config

log = logging.getLogger("metadata")


def find_test_list(raw_root: Path) -> Path | None:
    for dirpath, _d, files in os.walk(raw_root):
        if "List_of_testing_videos.txt" in files:
            return Path(dirpath) / "List_of_testing_videos.txt"
    return None


def read_test_list(path: Path) -> set[str]:
    """Lines look like: `1 YouTube-real/00170.mp4` -> returns {'YouTube-real/00170'}"""
    keys = set()
    for line in path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            keys.add(Path(parts[1]).with_suffix("").as_posix())
    return keys


def _stratified_pick(df: pd.DataFrame, ratio: float, seed: int) -> pd.Index:
    picked = []
    for _label, group in df.groupby("label"):
        picked.extend(group.sample(frac=ratio, random_state=seed).index.tolist())
    return pd.Index(picked)


def build(cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    log_path = cfg.path("faces_videos").parent / "preprocess_log.csv"
    if not log_path.exists():
        raise SystemExit(f"{log_path} not found - run scripts/preprocess_celebdf.py first.")
    df = pd.read_csv(log_path)
    df = df[(df["status"] == "ok") & (df["num_frames"] >= cfg.preprocessing.min_face_frames)].copy()
    df["video_id"] = df["category"] + "/" + df["source_path"].map(lambda p: Path(p).stem)
    df["label_id"] = df["label"].map(LABEL_TO_ID)
    seed = cfg.split.seed

    df["split"] = "train"
    test_list = find_test_list(cfg.path("raw_celebdf")) if cfg.split.use_official_test_list else None
    if test_list:
        keys = read_test_list(test_list)
        df.loc[df["video_id"].isin(keys), "split"] = "test"
        log.info("Official test list: %s (%d entries, %d matched)", test_list, len(keys),
                 (df["split"] == "test").sum())
    if (df["split"] == "test").sum() == 0:
        df.loc[_stratified_pick(df, 0.15, seed), "split"] = "test"
        log.info("Official test list not available - using stratified 15%% test split.")

    rest = df[df["split"] == "train"]
    df.loc[_stratified_pick(rest, cfg.split.val_ratio, seed), "split"] = "val"

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)   # shuffled
    cols = ["video_id", "category", "label", "label_id", "num_frames", "source_path",
            "face_path", "split"]
    out = cfg.path("global_csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(out, index=False)

    log.info("Wrote %s (%d videos)", out, len(df))
    log.info("\n%s", pd.crosstab(df["split"], df["label"], margins=True))
    return df[cols]


if __name__ == "__main__":
    build()
