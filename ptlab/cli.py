"""Common command-line flags shared by all projects."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from .utils import REPO_ROOT, get_device, output_dir, set_seed


def base_parser(
    description: str, *, epochs: int = 5, batch_size: int = 64, lr: float = 1e-3
) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--epochs", type=int, default=epochs)
    p.add_argument("--batch-size", type=int, default=batch_size)
    p.add_argument("--lr", type=float, default=lr, help="learning rate")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data", help="where datasets are downloaded")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs", help="checkpoints and figures")
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes")
    p.add_argument(
        "--smoke", action="store_true", help="tiny run on fake data (no downloads) to check the code works end to end"
    )
    p.add_argument("--show", action="store_true", help="open figures in a window as well as saving them")
    return p


def setup(args: argparse.Namespace, project: str) -> tuple[torch.device, Path]:
    """Seed, pick the device, create the output folder and configure logging."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not args.show:
        import matplotlib

        matplotlib.use("Agg")  # save figures without needing a display (servers, CI)
    set_seed(args.seed)
    if args.smoke:
        args.epochs = min(args.epochs, 1)
    device = get_device(args.device)
    out = output_dir(args.output_dir, project)
    logging.info("▶ %s | device=%s | epochs=%s | smoke=%s", project, device, args.epochs, args.smoke)
    return device, out
