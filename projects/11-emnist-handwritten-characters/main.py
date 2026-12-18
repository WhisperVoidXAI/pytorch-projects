"""11 · Handwritten character recognition (EMNIST Balanced, 47 classes).

A CNN with BatchNorm and Dropout for digits and letters. EMNIST images are stored transposed,
so each image is flipped and rotated back to upright (the original version only rotated, which
left the characters mirrored). Light augmentation helps with handwriting variation.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms
from torchvision.transforms import functional as TF

from ptlab import base_parser, fit, image_datasets, make_loaders, setup

# EMNIST "balanced": 10 digits + 26 uppercase + 11 distinct lowercase letters
EMNIST_BALANCED = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")


def fix_orientation(img):
    """EMNIST images are transposed: mirror horizontally then rotate 90° to make them upright."""
    return TF.rotate(TF.hflip(img), 90)


class EMNISTNet(nn.Module):
    def __init__(self, n_classes: int = 47):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.MaxPool2d(2),
            )  # fmt: skip

        self.features = nn.Sequential(block(1, 32), block(32, 64))  # 28 → 14 → 7
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(64 * 7 * 7, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, n_classes),
        )  # fmt: skip

    def forward(self, x):
        return self.classifier(self.features(x))


def main(argv=None):
    args = base_parser(__doc__, epochs=8, batch_size=128).parse_args(argv)
    device, out = setup(args, "11-emnist")
    base = [transforms.Lambda(fix_orientation), transforms.ToTensor(), transforms.Normalize((0.1751,), (0.3332,))]
    train_tf = transforms.Compose([transforms.RandomAffine(8, translate=(0.08, 0.08), scale=(0.9, 1.1)), *base])
    train, test, _ = image_datasets("EMNIST", args.data_dir, train_tf, transforms.Compose(base), smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers)

    model = EMNISTNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = fit(model, train_loader, test_loader, nn.CrossEntropyLoss(label_smoothing=0.1), optimizer,
                  device, args.epochs, scheduler=scheduler, checkpoint=out / "best.pt")  # fmt: skip
    history.plot(out / "history.png", args.show)
    print(f"best test accuracy: {history.best_val_acc:.2%} on {len(EMNIST_BALANCED)} classes")
    return history


if __name__ == "__main__":
    main()
