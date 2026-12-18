"""03 · MNIST digit classifier.

A fully-connected network (784 → 256 → 128 → 10) that recognises handwritten digits.
Inputs are normalised with the MNIST mean/std; the best checkpoint is saved.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms

from ptlab import base_parser, fit, image_datasets, make_loaders, setup

MNIST_MEAN, MNIST_STD = (0.1307,), (0.3081,)


class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )  # fmt: skip

    def forward(self, x):
        return self.net(x)


def main(argv=None):
    args = base_parser(__doc__, epochs=5).parse_args(argv)
    device, out = setup(args, "03-mnist")
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MNIST_MEAN, MNIST_STD)])
    train, test, _ = image_datasets("MNIST", args.data_dir, tf, smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers)

    model = DigitClassifier()
    history = fit(model, train_loader, test_loader, nn.CrossEntropyLoss(),
                  torch.optim.Adam(model.parameters(), lr=args.lr), device, args.epochs,
                  checkpoint=out / "best.pt")  # fmt: skip
    history.plot(out / "history.png", args.show)
    print(f"best test accuracy: {history.best_val_acc:.2%}")
    return history


if __name__ == "__main__":
    main()
