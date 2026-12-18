"""Reusable training and evaluation loops."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)

    @property
    def best_val_acc(self) -> float:
        return max(self.val_acc, default=0.0)

    def plot(self, path: str | Path, show: bool = False) -> Path:
        import matplotlib.pyplot as plt

        epochs = range(1, len(self.train_loss) + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        ax1.plot(epochs, self.train_loss, "o-", label="train")
        if self.val_loss:
            ax1.plot(epochs, self.val_loss, "o-", label="validation")
        ax1.set(title="Loss", xlabel="epoch")
        ax2.plot(epochs, self.train_acc, "o-", label="train")
        if self.val_acc:
            ax2.plot(epochs, self.val_acc, "o-", label="validation")
        ax2.set(title="Accuracy", xlabel="epoch", ylim=(0, 1))
        for ax in (ax1, ax2):
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        if show:
            plt.show()
        plt.close(fig)
        return Path(path)


def _accuracy(logits: torch.Tensor, targets: torch.Tensor) -> int:
    if logits.ndim == 1 or logits.shape[-1] == 1:  # binary with a single logit
        preds = (logits.view(-1) > 0).long()
        return int((preds == targets.view(-1).long()).sum())
    return int((logits.argmax(dim=1) == targets).sum())


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    target_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[float, float]:
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    use_amp = scaler is not None
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        loss_targets = target_fn(targets) if target_fn else targets

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(inputs)
            loss = criterion(outputs, loss_targets)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        correct += _accuracy(outputs.detach().float(), targets)
        seen += inputs.size(0)
    return total_loss / seen, correct / seen


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    target_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[float, float]:
    """Loss and accuracy in eval mode (Dropout off, BatchNorm uses running statistics)."""
    model.eval()
    total_loss, correct, seen = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss_targets = target_fn(targets) if target_fn else targets
        total_loss += criterion(outputs, loss_targets).item() * inputs.size(0)
        correct += _accuracy(outputs.float(), targets)
        seen += inputs.size(0)
    return total_loss / seen, correct / seen


@torch.no_grad()
def predict_all(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(predictions, labels)`` for a whole loader."""
    model.eval()
    preds, labels = [], []
    for inputs, targets in loader:
        preds.append(model(inputs.to(device)).argmax(dim=1).cpu())
        labels.append(targets)
    return torch.cat(preds), torch.cat(labels)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    *,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    amp: bool = False,
    target_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    checkpoint: str | Path | None = None,
) -> History:
    """Train for ``epochs``, evaluate after each one and keep the best checkpoint."""
    model.to(device)
    scaler = torch.amp.GradScaler(device.type) if amp and device.type == "cuda" else None
    if amp and scaler is None:
        logger.info("AMP requested but CUDA is not available — training in full precision.")
    history = History()

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler, target_fn)
        history.train_loss.append(tl)
        history.train_acc.append(ta)
        msg = f"epoch {epoch:>2}/{epochs} | train loss {tl:.4f} acc {ta:.2%}"

        if val_loader is not None:
            vl, va = evaluate(model, val_loader, criterion, device, target_fn)
            history.val_loss.append(vl)
            history.val_acc.append(va)
            msg += f" | val loss {vl:.4f} acc {va:.2%}"
            if checkpoint and va >= history.best_val_acc:
                from .utils import save_checkpoint

                save_checkpoint(model, checkpoint, epoch=epoch, val_acc=va)
        if scheduler is not None:
            scheduler.step()
        logger.info("%s | %.1fs", msg, time.perf_counter() - start)
    return history
