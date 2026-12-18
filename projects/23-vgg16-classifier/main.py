"""23 · VGG-16 image classifier on CIFAR-10.

VGG-16 built from a configuration list (13 conv layers in 5 blocks + classifier), with
BatchNorm after every convolution (VGG-16-BN) so it trains reliably from scratch. Works on
native 32×32 CIFAR-10 images (5 poolings → 1×1), which is ~16× cheaper than upscaling.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms

from ptlab import base_parser, count_parameters, fit, image_datasets, make_loaders, setup

# numbers = output channels of a 3×3 conv, "M" = 2×2 max-pool
VGG16_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]
CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def make_layers(cfg: list, batch_norm: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    channels = 3
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(2, 2))
            continue
        layers.append(nn.Conv2d(channels, v, 3, padding=1, bias=not batch_norm))
        if batch_norm:
            layers.append(nn.BatchNorm2d(v))
        layers.append(nn.ReLU(inplace=True))
        channels = v
    return nn.Sequential(*layers)


class VGG16(nn.Module):
    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.features = make_layers(VGG16_CFG)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(512, n_classes)
        )

    def forward(self, x):
        return self.classifier(nn.functional.adaptive_avg_pool2d(self.features(x), 1))


def main(argv=None):
    args = base_parser(__doc__, epochs=30, batch_size=128, lr=0.05).parse_args(argv)
    device, out = setup(args, "23-vgg16")
    norm = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    train_tf = transforms.Compose(
        [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm]
    )
    test_tf = transforms.Compose([transforms.ToTensor(), norm])
    train, test, _ = image_datasets("CIFAR10", args.data_dir, train_tf, test_tf, smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers)

    model = VGG16()
    print(f"VGG-16-BN parameters: {count_parameters(model):,}")
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = fit(model, train_loader, test_loader, nn.CrossEntropyLoss(), optimizer, device, args.epochs,
                  scheduler=scheduler, amp=True, checkpoint=out / "best.pt")  # fmt: skip
    history.plot(out / "history.png", args.show)
    print(f"best test accuracy: {history.best_val_acc:.2%}")
    return history


if __name__ == "__main__":
    main()
