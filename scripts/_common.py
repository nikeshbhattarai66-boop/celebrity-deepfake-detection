"""Shared helpers for the command-line scripts (adds project root to sys.path)."""
from __future__ import annotations

import logging
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")

try:
    from tqdm import tqdm  # noqa: F401
except ImportError:  # tqdm is optional
    def tqdm(it, **_kw):
        return it


def seed_everything(seed: int = 42) -> None:
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def rel(p: Path) -> str:
    """Path relative to the project root (portable CSVs), POSIX style."""
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()
