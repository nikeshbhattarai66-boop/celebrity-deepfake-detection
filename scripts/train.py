"""Stage 2 - train the ResNeXt50 + LSTM deepfake detector on Celeb-DF v2 face videos.

Reads data/Global.csv (train / val splits), trains end-to-end and saves:
  checkpoints/best_model.pt     best validation AUC (used by the web app)
  checkpoints/last_model.pt     last epoch (for resuming)
  results/history.csv           per-epoch loss / accuracy / AUC
  results/training_curves.png   accuracy + loss plots

Usage:
  python scripts/train.py
  python scripts/train.py --epochs 10 --batch-size 2 --seq-len 16
  python scripts/train.py --quick                 # tiny subset, checks the pipeline works
  python scripts/train.py --resume checkpoints/last_model.pt
"""
from __future__ import annotations

import argparse
import logging
import time

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from _common import ROOT, seed_everything  # noqa: F401
from deepfake.config import get_device, load_config
from deepfake.dataset import VideoSequenceDataset, balanced_sampler
from deepfake.model import DeepfakeDetector, save_checkpoint
from deepfake.training import (EarlyStopping, compute_metrics, predict_loader, save_json,
                               train_one_epoch)

log = logging.getLogger("train")


def plot_history(hist: pd.DataFrame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(hist.epoch, hist.train_acc, label="train"); ax[0].plot(hist.epoch, hist.val_acc, label="validation")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(hist.epoch, hist.train_loss, label="train"); ax[1].plot(hist.epoch, hist.val_loss, label="validation")
    ax[1].set_title("Loss"); ax[1].set_xlabel("epoch"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    cfg = load_config()
    tc = cfg.training
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=tc.epochs)
    ap.add_argument("--batch-size", type=int, default=tc.batch_size)
    ap.add_argument("--seq-len", type=int, default=tc.sequence_length)
    ap.add_argument("--lr", type=float, default=tc.lr)
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (auto if omitted)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-pretrained-backbone", action="store_true",
                    help="ignore checkpoints/pretrained_backbone.pt from stage 1")
    ap.add_argument("--quick", action="store_true", help="40 train / 20 val videos, 2 epochs")
    args = ap.parse_args()

    seed_everything(cfg.split.seed)
    device = get_device(args.device)
    df = pd.read_csv(cfg.path("global_csv"))
    train_df, val_df = df[df.split == "train"], df[df.split == "val"]
    if args.quick:
        train_df = train_df.groupby("label").head(20)
        val_df = val_df.groupby("label").head(10)
        args.epochs = min(args.epochs, 2)
    log.info("device=%s | train=%d (%s) | val=%d", device, len(train_df),
             train_df.label.value_counts().to_dict(), len(val_df))

    train_ds = VideoSequenceDataset(train_df, args.seq_len, train=True, frame_size=cfg.preprocessing.frame_size)
    val_ds = VideoSequenceDataset(val_df, args.seq_len, train=False, frame_size=cfg.preprocessing.frame_size)
    sampler = balanced_sampler(train_ds.labels()) if tc.balance_classes else None
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None,
                          num_workers=tc.num_workers, pin_memory=device.type == "cuda", drop_last=True,
                          persistent_workers=tc.num_workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, num_workers=tc.num_workers,
                        persistent_workers=tc.num_workers > 0)

    model_cfg = dict(cfg.model)
    model = DeepfakeDetector(**model_cfg).to(device)
    pre = cfg.path("checkpoints") / "pretrained_backbone.pt"
    if pre.exists() and not args.no_pretrained_backbone and not args.resume:
        model.backbone.load_state_dict(torch.load(pre, map_location=device)["backbone"])
        log.info("Loaded stage-1 pretrained backbone from %s", pre)

    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": tc.backbone_lr},
        {"params": list(model.lstm.parameters()) + list(model.classifier.parameters()), "lr": args.lr},
    ], weight_decay=tc.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=tc.amp and device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    stopper = EarlyStopping(tc.early_stopping_patience, mode="max")

    start_epoch, history = 1, []
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        start_epoch = ck.get("epoch", 0) + 1
        history = ck.get("history", [])
        stopper.best = ck.get("best_auc")
        log.info("Resumed from %s at epoch %d", args.resume, start_epoch)

    ckpt_dir, res_dir = cfg.path("checkpoints"), cfg.path("results")
    res_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        frozen = epoch <= tc.freeze_backbone_epochs
        model.set_backbone_trainable(not frozen)
        tl, ta = train_one_epoch(model, train_dl, optimizer, criterion, device, scaler, tc.amp,
                                 desc=f"epoch {epoch}")
        vl, y, p = predict_loader(model, val_dl, device, tc.amp)
        m = compute_metrics(y, p, confidence_threshold=cfg.inference.confidence_threshold)
        scheduler.step()

        row = {"epoch": epoch, "train_loss": tl, "train_acc": ta, "val_loss": vl,
               "val_acc": m["accuracy"], "val_auc": m["auc"], "val_f1_macro": m["f1_macro"],
               "lr": optimizer.param_groups[1]["lr"], "backbone_frozen": frozen,
               "time_sec": round(time.time() - t0, 1)}
        history.append(row)
        log.info("epoch %3d | train loss %.4f acc %.4f | val loss %.4f acc %.4f auc %.4f | %.0fs%s",
                 epoch, tl, ta, vl, m["accuracy"], m["auc"], row["time_sec"], " (backbone frozen)" if frozen else "")

        score = m["auc"] if m["auc"] == m["auc"] else m["accuracy"]
        improved, stop = stopper.step(score)
        extra = {"epoch": epoch, "sequence_length": args.seq_len, "val_accuracy": m["accuracy"],
                 "val_auc": m["auc"], "val_metrics": m, "history": history, "best_auc": stopper.best,
                 "frame_size": cfg.preprocessing.frame_size}
        if improved:
            save_checkpoint(ckpt_dir / "best_model.pt", model, model_cfg, extra)
            log.info("  ✓ new best model saved (val AUC %.4f)", score)
        save_checkpoint(ckpt_dir / "last_model.pt", model, model_cfg,
                        {**extra, "optimizer": optimizer.state_dict()})

        hist = pd.DataFrame(history)
        hist.to_csv(res_dir / "history.csv", index=False)
        plot_history(hist, res_dir / "training_curves.png")
        if stop:
            log.info("Early stopping: no improvement for %d epochs.", tc.early_stopping_patience)
            break

    save_json({"best_val_score": stopper.best, "epochs_run": len(history)}, res_dir / "train_summary.json")
    log.info("Training finished. Best model: %s", ckpt_dir / "best_model.pt")
    log.info("Next: python scripts/evaluate.py")


if __name__ == "__main__":
    main()
