"""29 · Training with Automatic Mixed Precision (AMP).

Trains the same CNN in FP32 and with AMP (``torch.autocast`` + ``torch.amp.GradScaler``, the
current API — ``torch.cuda.amp`` is deprecated) and compares speed, peak GPU memory and accuracy.
On a CPU-only machine AMP is skipped gracefully (the original crashed or silently did nothing).
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms

from ptlab import base_parser, fit, image_datasets, make_loaders, setup

CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def small_cnn() -> nn.Module:
    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(
        block(3, 64), block(64, 128), block(128, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10)
    )


def main(argv=None) -> dict:
    args = base_parser(__doc__, epochs=3, batch_size=256).parse_args(argv)
    device, _ = setup(args, "29-amp")
    norm = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    train, test, _ = image_datasets(
        "CIFAR10", args.data_dir, transforms.Compose([transforms.ToTensor(), norm]), smoke=args.smoke
    )
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers)

    modes = [False, True] if device.type == "cuda" else [False]
    if device.type != "cuda":
        print("CUDA not available: running the FP32 baseline only (AMP needs a GPU to make a difference).")

    results = {}
    for amp in modes:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        start = time.perf_counter()
        model = small_cnn()
        h = fit(
            model,
            train_loader,
            test_loader,
            nn.CrossEntropyLoss(),
            torch.optim.Adam(model.parameters(), lr=args.lr),
            device,
            args.epochs,
            amp=amp,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else float("nan")
        results["AMP" if amp else "FP32"] = (time.perf_counter() - start, peak, h.val_acc[-1])

    print("\nmode | time (s) | peak GPU MB | test accuracy")
    for name, (secs, mem, acc) in results.items():
        print(f"{name:<4} | {secs:8.1f} | {mem:11.0f} | {acc:.2%}")
    if len(results) == 2:
        print(f"AMP speed-up: {results['FP32'][0] / results['AMP'][0]:.2f}×")
    return results


if __name__ == "__main__":
    main()
