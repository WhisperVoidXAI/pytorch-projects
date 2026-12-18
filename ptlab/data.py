"""Dataset helpers with a ``--smoke`` mode that swaps real datasets for small fake ones."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

# name -> (constructor, image shape (C, H, W), number of classes)
DATASETS: dict[str, tuple[Callable, tuple[int, int, int], int]] = {
    "MNIST": (datasets.MNIST, (1, 28, 28), 10),
    "FashionMNIST": (datasets.FashionMNIST, (1, 28, 28), 10),
    "CIFAR10": (datasets.CIFAR10, (3, 32, 32), 10),
    "EMNIST": (lambda **kw: datasets.EMNIST(split="balanced", **kw), (1, 28, 28), 47),
}

SMOKE_TRAIN, SMOKE_TEST = 128, 64


def image_datasets(
    name: str,
    data_dir: Path,
    train_transform: Callable | None = None,
    test_transform: Callable | None = None,
    smoke: bool = False,
) -> tuple[Dataset, Dataset, list[str]]:
    """Return ``(train, test, class_names)`` for a torchvision dataset.

    In smoke mode a ``FakeData`` dataset with the same image shape and number of classes is
    returned, so the full pipeline can be exercised in seconds without downloading anything.
    """
    ctor, shape, n_classes = DATASETS[name]
    train_transform = train_transform or transforms.ToTensor()
    test_transform = test_transform or train_transform

    if smoke:
        c, h, w = shape
        fake = dict(image_size=(c, h, w), num_classes=n_classes)
        train = datasets.FakeData(SMOKE_TRAIN, transform=train_transform, random_offset=0, **fake)
        test = datasets.FakeData(SMOKE_TEST, transform=test_transform, random_offset=SMOKE_TRAIN, **fake)
        return train, test, [f"class_{i}" for i in range(n_classes)]

    train = ctor(root=str(data_dir), train=True, download=True, transform=train_transform)
    test = ctor(root=str(data_dir), train=False, download=True, transform=test_transform)
    return train, test, list(getattr(train, "classes", [str(i) for i in range(n_classes)]))


def make_loaders(
    train: Dataset, test: Dataset, batch_size: int, num_workers: int = 0, test_batch_size: int = 512
) -> tuple[DataLoader, DataLoader]:
    pin = torch.cuda.is_available()
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin),
        DataLoader(test, batch_size=test_batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
    )
