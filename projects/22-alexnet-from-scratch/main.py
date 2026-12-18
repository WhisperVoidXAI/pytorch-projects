"""22 · AlexNet from scratch (Krizhevsky et al., 2012) on CIFAR-10.

Five convolutional layers and three fully-connected layers with Dropout, as in the paper.
An ``AdaptiveAvgPool2d((6, 6))`` before the classifier (as in torchvision) lets the network
accept any input size. CIFAR-10 images are upscaled (default 224 px; ``--img-size 128`` is
much faster on modest GPUs).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms

from ptlab import base_parser, count_parameters, fit, image_datasets, make_loaders, setup
from ptlab.transfer import IMAGENET_MEAN, IMAGENET_STD


class AlexNet(nn.Module):
    def __init__(self, n_classes: int = 10, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )  # fmt: skip
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(256 * 6 * 6, 4096), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(4096, 4096), nn.ReLU(inplace=True),
            nn.Linear(4096, n_classes),
        )  # fmt: skip

    def forward(self, x):
        return self.classifier(torch.flatten(self.avgpool(self.features(x)), 1))


def main(argv=None):
    parser = base_parser(__doc__, epochs=10, batch_size=128, lr=1e-4)
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args(argv)
    device, out = setup(args, "22-alexnet")
    size = 64 if args.smoke else args.img_size
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    train_tf = transforms.Compose(
        [transforms.Resize(size), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm]
    )
    test_tf = transforms.Compose([transforms.Resize(size), transforms.ToTensor(), norm])
    train, test, _ = image_datasets("CIFAR10", args.data_dir, train_tf, test_tf, smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers, test_batch_size=256)

    model = AlexNet()
    print(f"AlexNet parameters: {count_parameters(model):,}")
    history = fit(model, train_loader, test_loader, nn.CrossEntropyLoss(),
                  torch.optim.Adam(model.parameters(), lr=args.lr), device, args.epochs,
                  amp=True, checkpoint=out / "best.pt")  # fmt: skip
    history.plot(out / "history.png", args.show)
    print(f"best test accuracy: {history.best_val_acc:.2%}")
    return history


if __name__ == "__main__":
    main()
