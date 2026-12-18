"""09 · Batch Normalization.

Trains the same MLP on Fashion-MNIST with and without ``BatchNorm1d`` and compares
convergence. Shows why ``model.eval()`` matters: in eval mode BatchNorm uses its running
statistics instead of the current batch's, so single-image predictions are stable.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms

from ptlab import base_parser, fit, image_datasets, make_loaders, setup


def mlp(batch_norm: bool) -> nn.Sequential:
    def block(cin, cout):
        layers = [nn.Linear(cin, cout)]
        if batch_norm:
            layers.append(nn.BatchNorm1d(cout))
        return [*layers, nn.ReLU()]

    return nn.Sequential(nn.Flatten(), *block(784, 256), *block(256, 128), nn.Linear(128, 10))


def main(argv=None) -> dict:
    args = base_parser(__doc__, epochs=5, lr=0.01).parse_args(argv)
    device, out = setup(args, "09-batch-norm")
    train, test, _ = image_datasets("FashionMNIST", args.data_dir, transforms.ToTensor(), smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers)

    histories = {}
    for bn in (False, True):
        torch.manual_seed(args.seed)
        model = mlp(bn)
        # SGD with a relatively high learning rate makes the stabilising effect of BN visible
        histories[bn] = fit(
            model,
            train_loader,
            test_loader,
            nn.CrossEntropyLoss(),
            torch.optim.SGD(model.parameters(), lr=args.lr),
            device,
            args.epochs,
        )

    import matplotlib.pyplot as plt

    for bn, h in histories.items():
        plt.plot(range(1, args.epochs + 1), h.val_acc, "o-", label="with BatchNorm" if bn else "without BatchNorm")
    plt.xlabel("epoch")
    plt.ylabel("test accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(out / "batchnorm_comparison.png", dpi=120)
    plt.close()

    for bn, h in histories.items():
        print(f"{'with' if bn else 'without':>7} BatchNorm → test accuracy {h.val_acc[-1]:.2%}")
    return histories


if __name__ == "__main__":
    main()
