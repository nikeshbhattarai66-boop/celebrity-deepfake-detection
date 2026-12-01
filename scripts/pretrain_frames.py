"""Stage 1 (optional) - frame-level pretraining of the ResNeXt50 backbone.

Data:
  FAKE : random frames of Celeb-synthesis face videos (train split of Global.csv)
  REAL : random frames of Celeb-real / YouTube-real face videos  +  CelebA face images

Sampling is balanced by source: 50% fake frames, 25% real video frames, 25% CelebA faces,
so the network cannot simply learn "CelebA image = real".

Output: checkpoints/pretrained_backbone.pt  (loaded automatically by scripts/train.py)

Usage:
  python scripts/pretrain_frames.py
  python scripts/pretrain_frames.py --no-celeba --epochs 3
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from _common import ROOT, seed_everything  # noqa: F401
from deepfake.config import get_device, load_config
from deepfake.dataset import FrameDataset
from deepfake.model import FrameClassifier
from deepfake.training import compute_metrics, predict_loader, train_one_epoch

log = logging.getLogger("pretrain")


def make_items(df_videos: pd.DataFrame, celeba: pd.DataFrame | None, split: str, per_video: int):
    items = []
    for _, r in df_videos[df_videos["split"] == split].iterrows():
        group = "fake" if r["label_id"] == 1 else "real_video"
        items += [{"path": r["face_path"], "label_id": int(r["label_id"]), "kind": "video",
                   "group": group}] * per_video
    if celeba is not None:
        for _, r in celeba[celeba["split"] == split].iterrows():
            items.append({"path": r["path"], "label_id": 0, "kind": "image", "group": "celeba"})
    return items


def group_sampler(items):
    share = {"fake": 0.5, "real_video": 0.25, "celeba": 0.25}
    present = {it["group"] for it in items}
    total_share = sum(share[g] for g in present)
    counts = {g: sum(it["group"] == g for it in items) for g in present}
    w = [share[it["group"]] / total_share / counts[it["group"]] for it in items]
    return WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(items), replacement=True)


def main():
    cfg = load_config()
    pc = cfg.pretraining
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=pc.epochs)
    ap.add_argument("--batch-size", type=int, default=pc.batch_size)
    ap.add_argument("--no-celeba", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    seed_everything(cfg.split.seed)
    device = get_device(args.device)

    videos = pd.read_csv(cfg.path("global_csv"))
    celeba = None
    if not args.no_celeba and cfg.path("celeba_csv").exists():
        celeba = pd.read_csv(cfg.path("celeba_csv"))
        log.info("Using %d CelebA faces as extra REAL samples", len(celeba))
    elif not args.no_celeba:
        log.warning("celeba_frames.csv not found - run scripts/preprocess_celeba.py (continuing without it)")

    train_items = make_items(videos, celeba, "train", pc.frames_per_video)
    val_items = make_items(videos, celeba, "val", 2)
    log.info("frames: train=%d val=%d | device=%s", len(train_items), len(val_items), device)

    nw = cfg.training.num_workers
    train_dl = DataLoader(FrameDataset(train_items, train=True), batch_size=args.batch_size,
                          sampler=group_sampler(train_items), num_workers=nw, pin_memory=True)
    val_dl = DataLoader(FrameDataset(val_items, train=False), batch_size=args.batch_size,
                        num_workers=nw)

    model = FrameClassifier(pretrained=cfg.model.pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=pc.lr, weight_decay=cfg.training.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.training.amp and device.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best = -1
    out = cfg.path("checkpoints") / "pretrained_backbone.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(1, args.epochs + 1):
        tl, ta = train_one_epoch(model, train_dl, opt, crit, device, scaler, cfg.training.amp,
                                 desc=f"pretrain {ep}")
        vl, y, p = predict_loader(model, val_dl, device, cfg.training.amp)
        m = compute_metrics(y, p)
        log.info("epoch %d | train loss %.4f acc %.4f | val loss %.4f acc %.4f auc %.4f",
                 ep, tl, ta, vl, m["accuracy"], m["auc"])
        score = m["auc"] if m["auc"] == m["auc"] else m["accuracy"]
        if score > best:
            best = score
            torch.save({"backbone": model.backbone.state_dict(), "epoch": ep, "val": m}, out)
            log.info("  saved backbone -> %s", out)


if __name__ == "__main__":
    main()
