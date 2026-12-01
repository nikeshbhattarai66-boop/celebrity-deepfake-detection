"""Evaluate the trained model on the test split (official Celeb-DF v2 test list).

Outputs in results/:
  test_metrics.json, test_predictions.csv, confusion_matrix.png, roc_curve.png

Usage:
  python scripts/evaluate.py
  python scripts/evaluate.py --split val --checkpoint checkpoints/last_model.pt
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from _common import ROOT  # noqa: F401
from deepfake.config import get_device, load_config
from deepfake.dataset import VideoSequenceDataset
from deepfake.model import load_detector
from deepfake.training import compute_metrics, predict_loader, save_json

log = logging.getLogger("evaluate")


def plots(y, p, cm, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    cm = np.array(cm)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1], ["REAL", "FAKE"]); ax.set_yticks([0, 1], ["REAL", "FAKE"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix")
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix.png", dpi=150); plt.close(fig)

    if len(set(y)) == 2:
        fpr, tpr, _ = roc_curve(y, p)
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        ax.plot(fpr, tpr, lw=2, label="ResNeXt50 + LSTM"); ax.plot([0, 1], [0, 1], "--", c="grey")
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_title("ROC curve"); ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out_dir / "roc_curve.png", dpi=150); plt.close(fig)


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=str(cfg.path("checkpoints") / "best_model.pt"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = get_device(args.device)

    model, ck = load_detector(args.checkpoint, device)
    seq_len = int(ck.get("sequence_length", cfg.training.sequence_length))
    df = pd.read_csv(cfg.path("global_csv"))
    df = df[df.split == args.split].reset_index(drop=True)
    dl = DataLoader(VideoSequenceDataset(df, seq_len, train=False), batch_size=cfg.training.batch_size,
                    num_workers=cfg.training.num_workers)
    _, y, p = predict_loader(model, dl, device, cfg.training.amp, desc=args.split)
    m = compute_metrics(y, p, confidence_threshold=cfg.inference.confidence_threshold)
    m.update({"split": args.split, "checkpoint": args.checkpoint, "checkpoint_epoch": ck.get("epoch")})

    out = cfg.path("results"); out.mkdir(parents=True, exist_ok=True)
    save_json(m, out / f"{args.split}_metrics.json")
    df["p_fake"] = p
    df["predicted"] = np.where(p >= 0.5, "FAKE", "REAL")
    df["confidence"] = np.maximum(p, 1 - p)
    df.to_csv(out / f"{args.split}_predictions.csv", index=False)
    plots(y, p, m["confusion_matrix"], out)

    log.info("%s results (%d videos)", args.split.upper(), m["num_samples"])
    for k in ["accuracy", "auc", "f1_macro", "precision_fake", "recall_fake", "precision_real",
              "recall_real", "uncertain_rate", "accuracy_on_confident"]:
        log.info("  %-22s %.4f", k, m[k])
    log.info("  confusion matrix [[TN FP][FN TP]] = %s", m["confusion_matrix"])
    log.info("Saved to %s", out)


if __name__ == "__main__":
    main()
