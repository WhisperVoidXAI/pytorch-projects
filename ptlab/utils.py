"""Device, reproducibility and file helpers."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent


def get_device(preferred: str = "auto") -> torch.device:
    """Return CUDA, Apple-silicon MPS or CPU (``preferred`` can force one)."""
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Make runs reproducible (as far as the hardware allows)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def output_dir(base: str | Path, project: str) -> Path:
    path = Path(base) / project
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_checkpoint(model: nn.Module, path: str | Path, **extra) -> Path:
    """Save weights plus metadata (accuracy, epoch, class names, ...)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), **extra}, path)
    return path
