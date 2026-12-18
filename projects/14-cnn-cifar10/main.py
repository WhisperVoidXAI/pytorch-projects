"""14 · CNN on CIFAR-10.

A VGG-style CNN (3 blocks of Conv-BN-ReLU ×2 + MaxPool) with data augmentation, AdamW,
a one-cycle learning-rate schedule and label smoothing. Reaches ~85% in 20 epochs on a GPU
(the original 2-layer CNN plateaued around 70%).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms

from ptlab import base_parser, count_parameters, fit, image_datasets, make_loaders, setup

CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )  # fmt: skip


class CIFAR10CNN(nn.Module):
    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 64), conv_block(64, 128), conv_block(128, 256))  # 32→16→8→4
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def main(argv=None):
    args = base_parser(__doc__, epochs=20, batch_size=128, lr=3e-3).parse_args(argv)
    device, out = setup(args, "14-cnn-cifar10")
    norm = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    train_tf = transforms.Compose(
        [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm]
    )
    test_tf = transforms.Compose([transforms.ToTensor(), norm])
    train, test, _ = image_datasets("CIFAR10", args.data_dir, train_tf, test_tf, smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers)

    model = CIFAR10CNN()
    print(f"trainable parameters: {count_parameters(model):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.epochs)
    history = fit(model, train_loader, test_loader, nn.CrossEntropyLoss(label_smoothing=0.1), optimizer,
                  device, args.epochs, scheduler=scheduler, checkpoint=out / "best.pt")  # fmt: skip
    history.plot(out / "history.png", args.show)
    print(f"best test accuracy: {history.best_val_acc:.2%}")
    return history


if __name__ == "__main__":
    main()
