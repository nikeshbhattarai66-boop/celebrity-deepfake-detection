"""Training / evaluation loops and metrics shared by the scripts and notebooks."""
from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

try:
    from tqdm import tqdm
except ImportError:  # optional
    def tqdm(it, **_kw):
        return it


def autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None, amp=True,
                    grad_clip: float = 1.0, desc="train"):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for x, y in tqdm(loader, desc=desc, leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device, amp):
            logits = model(x)
            loss = criterion(logits, y)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        seen += y.size(0)
    return total_loss / max(1, seen), correct / max(1, seen)


@torch.no_grad()
def predict_loader(model, loader, device, amp=True, desc="eval"):
    """Returns (mean loss, labels array, P(fake) array)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    losses, labels, probs = [], [], []
    for x, y in tqdm(loader, desc=desc, leave=False):
        x, y = x.to(device), y.to(device)
        with autocast(device, amp):
            logits = model(x)
        losses.append(criterion(logits.float(), y).item() * y.size(0))
        probs.append(torch.softmax(logits.float(), 1)[:, 1].cpu().numpy())
        labels.append(y.cpu().numpy())
    labels = np.concatenate(labels) if labels else np.array([])
    probs = np.concatenate(probs) if probs else np.array([])
    return sum(losses) / max(1, len(labels)), labels, probs


def compute_metrics(labels: np.ndarray, p_fake: np.ndarray, threshold: float = 0.5,
                    confidence_threshold: float | None = None) -> dict:
    preds = (p_fake >= threshold).astype(int)
    m = {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision_fake": float(precision_score(labels, preds, zero_division=0)),
        "recall_fake": float(recall_score(labels, preds, zero_division=0)),
        "f1_fake": float(f1_score(labels, preds, zero_division=0)),
        "precision_real": float(precision_score(labels, preds, pos_label=0, zero_division=0)),
        "recall_real": float(recall_score(labels, preds, pos_label=0, zero_division=0)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1]).tolist(),
        "num_samples": int(len(labels)),
    }
    try:
        m["auc"] = float(roc_auc_score(labels, p_fake))
    except ValueError:  # only one class present
        m["auc"] = float("nan")
    if confidence_threshold is not None:
        conf = np.maximum(p_fake, 1 - p_fake)
        sure = conf >= confidence_threshold
        m["uncertain_rate"] = float(1 - sure.mean())
        m["accuracy_on_confident"] = float(accuracy_score(labels[sure], preds[sure])) if sure.any() else float("nan")
    return m


def save_json(obj, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)


class EarlyStopping:
    def __init__(self, patience: int = 8, mode: str = "max"):
        self.patience, self.mode = patience, mode
        self.best, self.bad_epochs = None, 0

    def step(self, value: float) -> tuple[bool, bool]:
        """Returns (improved, should_stop)."""
        better = (self.best is None or (value > self.best if self.mode == "max" else value < self.best))
        if better:
            self.best, self.bad_epochs = value, 0
        else:
            self.bad_epochs += 1
        return better, self.bad_epochs >= self.patience
