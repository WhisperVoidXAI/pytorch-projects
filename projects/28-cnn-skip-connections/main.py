"""28 · Custom CNN with skip connections (residual blocks) on CIFAR-10.

Implements a ResNet-style ``ResidualBlock`` — output = ReLU(F(x) + shortcut(x)) — including
a 1×1 projection shortcut when the number of channels or the resolution changes, and compares
a deep plain CNN against the same depth with skip connections.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms

from ptlab import base_parser, count_parameters, fit, image_datasets, make_loaders, setup

CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


class ResidualBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, skip: bool = True):
        super().__init__()
        self.skip = skip
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout),
        )  # fmt: skip
        if stride != 1 or cin != cout:  # projection so shapes match for the addition
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.body(x)
        if self.skip:
            out = out + self.shortcut(x)
        return torch.relu(out)


class SkipCNN(nn.Module):
    def __init__(self, skip: bool = True, n_classes: int = 10, blocks_per_stage: int = 3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(True))
        layers, cin = [], 32
        for cout, stride in [(32, 1), (64, 2), (128, 2)]:
            for i in range(blocks_per_stage):
                layers.append(ResidualBlock(cin, cout, stride if i == 0 else 1, skip))
                cin = cout
        self.stages = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.stages(self.stem(x)))


def main(argv=None) -> dict:
    args = base_parser(__doc__, epochs=10, batch_size=128).parse_args(argv)
    device, out = setup(args, "28-skip-connections")
    norm = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    train_tf = transforms.Compose(
        [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm]
    )
    train, test, _ = image_datasets(
        "CIFAR10", args.data_dir, train_tf, transforms.Compose([transforms.ToTensor(), norm]), smoke=args.smoke
    )
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers)

    histories = {}
    for skip in (False, True):
        torch.manual_seed(args.seed)
        model = SkipCNN(skip=skip)
        name = "with skip connections" if skip else "plain (no skips)"
        print(f"\n{name}: {count_parameters(model):,} parameters")
        histories[name] = fit(
            model,
            train_loader,
            test_loader,
            nn.CrossEntropyLoss(),
            torch.optim.Adam(model.parameters(), lr=args.lr),
            device,
            args.epochs,
            amp=True,
        )

    import matplotlib.pyplot as plt

    for name, h in histories.items():
        plt.plot(range(1, args.epochs + 1), h.val_acc, "o-", label=name)
    plt.xlabel("epoch")
    plt.ylabel("test accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(out / "skip_vs_plain.png", dpi=120)
    plt.close()
    for name, h in histories.items():
        print(f"{name:<24} best test accuracy {h.best_val_acc:.2%}")
    return histories


if __name__ == "__main__":
    main()
