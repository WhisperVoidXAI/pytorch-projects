"""07 · Multi-layer perceptron with Dropout.

Trains the same MLP on Fashion-MNIST with and without Dropout and compares the gap between
training and test accuracy (overfitting). Evaluation runs in ``model.eval()`` mode so Dropout
is switched off — forgetting this is a classic bug that lowers test accuracy.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms

from ptlab import base_parser, fit, image_datasets, make_loaders, setup


def mlp(dropout: float) -> nn.Module:
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 512), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(256, 10),
    )  # fmt: skip


def main(argv=None) -> dict:
    parser = base_parser(__doc__, epochs=10)
    parser.add_argument("--dropout", type=float, default=0.5)
    args = parser.parse_args(argv)
    device, out = setup(args, "07-mlp-dropout")

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    train, test, _ = image_datasets("FashionMNIST", args.data_dir, tf, smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers)

    results = {}
    for p in (0.0, args.dropout):
        torch.manual_seed(args.seed)
        model = mlp(p)
        h = fit(
            model,
            train_loader,
            test_loader,
            nn.CrossEntropyLoss(),
            torch.optim.Adam(model.parameters(), lr=args.lr),
            device,
            args.epochs,
        )
        h.plot(out / f"history_dropout_{p}.png", args.show)
        results[p] = (h.train_acc[-1], h.val_acc[-1])

    print("\n dropout | train acc | test acc | gap")
    for p, (tr, te) in results.items():
        print(f"   {p:.1f}   |  {tr:7.2%}  | {te:7.2%} | {tr - te:+.2%}")
    return results


if __name__ == "__main__":
    main()
