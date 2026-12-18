"""21 · LeNet-5 (LeCun et al., 1998) on MNIST.

The classic architecture: two convolution + average-pooling stages with tanh, then three
fully-connected layers. MNIST's 28×28 digits are padded to the original 32×32 input size,
so the feature-map sizes match the paper (6@28×28 → 6@14×14 → 16@10×10 → 16@5×5 → 120 → 84 → 10).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms

from ptlab import base_parser, count_parameters, fit, image_datasets, make_loaders, setup


class LeNet5(nn.Module):
    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5), nn.Tanh(), nn.AvgPool2d(2),   # 32 → 28 → 14
            nn.Conv2d(6, 16, kernel_size=5), nn.Tanh(), nn.AvgPool2d(2),  # 14 → 10 → 5
        )  # fmt: skip
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120), nn.Tanh(),
            nn.Linear(120, 84), nn.Tanh(),
            nn.Linear(84, n_classes),
        )  # fmt: skip

    def forward(self, x):
        return self.classifier(self.features(x))


def main(argv=None):
    args = base_parser(__doc__, epochs=5).parse_args(argv)
    device, out = setup(args, "21-lenet5")
    tf = transforms.Compose([transforms.Pad(2), transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train, test, _ = image_datasets("MNIST", args.data_dir, tf, smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers)

    model = LeNet5()
    print(f"LeNet-5 parameters: {count_parameters(model):,}")  # ≈ 61.7K, as in the paper
    history = fit(
        model,
        train_loader,
        test_loader,
        nn.CrossEntropyLoss(),
        torch.optim.Adam(model.parameters(), lr=args.lr),
        device,
        args.epochs,
        checkpoint=out / "best.pt",
    )
    history.plot(out / "history.png", args.show)
    print(f"best test accuracy: {history.best_val_acc:.2%}")
    return history


if __name__ == "__main__":
    main()
