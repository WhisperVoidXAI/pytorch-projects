"""04 · Binary image classifier (cats vs dogs).

A small CNN trained on an ``ImageFolder`` dataset. Put images in::

    data/cats_vs_dogs/train/cat/*.jpg   data/cats_vs_dogs/train/dog/*.jpg
    data/cats_vs_dogs/val/cat/*.jpg     data/cats_vs_dogs/val/dog/*.jpg

(If there is no ``val`` folder, 20% of ``train`` is held out.) The model outputs one logit and
is trained with ``BCEWithLogitsLoss``; training uses flip/rotation augmentation.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torch.utils.data import random_split
from torchvision import datasets, transforms

from ptlab import base_parser, fit, make_loaders, setup

IMG = 128
NORM = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # one value per RGB channel


class CatDogCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.head(self.features(x))


def load_data(args):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG, scale=(0.8, 1.0)), transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10), transforms.ToTensor(), NORM,
    ])  # fmt: skip
    test_tf = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(), NORM])
    if args.smoke:
        fake = dict(image_size=(3, IMG, IMG), num_classes=2)
        return datasets.FakeData(64, transform=train_tf, **fake), datasets.FakeData(32, transform=test_tf, **fake)

    root = args.data_dir / "cats_vs_dogs"
    if not (root / "train").exists():
        raise SystemExit(f"Dataset not found. Expected folders like {root / 'train' / 'cat'} — see the README.")
    if (root / "val").exists():
        return datasets.ImageFolder(root / "train", train_tf), datasets.ImageFolder(root / "val", test_tf)
    full = datasets.ImageFolder(root / "train", train_tf)
    n_val = len(full) // 5
    return random_split(full, [len(full) - n_val, n_val])


def main(argv=None):
    args = base_parser(__doc__, epochs=10, batch_size=32).parse_args(argv)
    device, out = setup(args, "04-cats-vs-dogs")
    train, val = load_data(args)
    train_loader, val_loader = make_loaders(train, val, args.batch_size, args.num_workers, test_batch_size=64)

    model = CatDogCNN()
    history = fit(model, train_loader, val_loader, nn.BCEWithLogitsLoss(),
                  torch.optim.Adam(model.parameters(), lr=args.lr), device, args.epochs,
                  target_fn=lambda y: y.float().unsqueeze(1), checkpoint=out / "best.pt")  # fmt: skip
    history.plot(out / "history.png", args.show)
    print(f"best validation accuracy: {history.best_val_acc:.2%}")
    return history


if __name__ == "__main__":
    main()
