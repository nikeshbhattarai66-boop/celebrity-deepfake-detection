"""ResNeXt50 + LSTM deepfake detector.

                 ┌──────────── per frame ────────────┐
 video (B,T,3,224,224) ─► ResNeXt50_32x4d ─► 2048-d ─► LSTM ─► temporal mean ─► FC ─► {REAL, FAKE}
                 (spatial artefacts: blending,        (temporal inconsistencies:
                  texture, colour mismatch)            blinking, lip-sync, flicker)
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

FEATURE_DIM = 2048


def build_backbone(pretrained: bool = True) -> nn.Module:
    weights = models.ResNeXt50_32X4D_Weights.IMAGENET1K_V2 if pretrained else None
    net = models.resnext50_32x4d(weights=weights)
    # drop avgpool + fc -> output feature map (N, 2048, 7, 7)
    return nn.Sequential(*list(net.children())[:-2])


class DeepfakeDetector(nn.Module):
    def __init__(self, num_classes: int = 2, lstm_hidden: int = 512, lstm_layers: int = 1,
                 bidirectional: bool = False, dropout: float = 0.4, pretrained: bool = True,
                 **_unused):
        super().__init__()
        self.backbone = build_backbone(pretrained)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.lstm = nn.LSTM(FEATURE_DIM, lstm_hidden, num_layers=lstm_layers, batch_first=True,
                            bidirectional=bidirectional,
                            dropout=dropout if lstm_layers > 1 else 0.0)
        out_dim = lstm_hidden * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(out_dim, num_classes)

    def frame_features(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, 3, H, W) -> (B, T, 2048)"""
        b, t = x.shape[:2]
        fmap = self.backbone(x.flatten(0, 1))
        return self.pool(fmap).flatten(1).view(b, t, FEATURE_DIM)

    def forward(self, x: torch.Tensor, return_frame_logits: bool = False):
        feats = self.frame_features(x)
        seq, _ = self.lstm(feats)                       # (B, T, H)
        logits = self.classifier(self.dropout(seq.mean(dim=1)))
        if return_frame_logits:
            # score of the LSTM state at each time-step -> per-frame suspicion timeline
            return logits, self.classifier(seq)
        return logits

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = trainable


class FrameClassifier(nn.Module):
    """ResNeXt50 + linear head, used for optional frame-level pretraining (stage 1)."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.backbone = build_backbone(pretrained)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(FEATURE_DIM, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.backbone(x)).flatten(1))


# ----------------------------------------------------------------------------
# checkpoint helpers
# ----------------------------------------------------------------------------
def save_checkpoint(path: str | Path, model: nn.Module, model_cfg: dict, extra: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "model_cfg": dict(model_cfg),
                **(extra or {})}, path)


def load_detector(path: str | Path, device: torch.device | str = "cpu"):
    """Load a DeepfakeDetector checkpoint. Returns (model, checkpoint_dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ckpt.get("model_cfg", {}))
    cfg["pretrained"] = False                         # weights come from the checkpoint
    model = DeepfakeDetector(**cfg)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
