"""20 · Manual batching vs DataLoader.

Trains the same model for the same number of epochs in two ways and compares time and accuracy:

* manual slicing of pre-loaded tensors (fast, but no shuffling or transforms unless you add them),
* ``torch.utils.data.DataLoader`` (shuffling, transforms, parallel workers, pinned memory).

The manual version here also shuffles each epoch — without it the model sees batches in the
same order every epoch, which usually hurts generalisation.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms

from ptlab import base_parser, evaluate, image_datasets, make_loaders, setup


def simple_nn() -> nn.Module:
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))


def stack_dataset(ds) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = zip(*(ds[i] for i in range(len(ds))), strict=True)
    return torch.stack(xs), torch.tensor(ys)


def main(argv=None) -> dict:
    args = base_parser(__doc__, epochs=2, lr=0.05).parse_args(argv)
    device, _ = setup(args, "20-batching")
    train, test, _ = image_datasets("MNIST", args.data_dir, transforms.ToTensor(), smoke=args.smoke)
    _, test_loader = make_loaders(train, test, args.batch_size)
    criterion = nn.CrossEntropyLoss()
    results = {}

    # 1) manual batching over tensors already in memory
    X, Y = stack_dataset(train)
    X, Y = X.to(device), Y.to(device)
    torch.manual_seed(args.seed)
    model = simple_nn().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    start = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        perm = torch.randperm(len(X), device=device)
        for i in range(0, len(X), args.batch_size):
            idx = perm[i : i + args.batch_size]
            loss = criterion(model(X[idx]), Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    results["manual batching"] = (time.perf_counter() - start, evaluate(model, test_loader, criterion, device)[1])

    # 2) DataLoader
    train_loader, _ = make_loaders(train, test, args.batch_size, args.num_workers)
    torch.manual_seed(args.seed)
    model = simple_nn().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    start = time.perf_counter()
    for _ in range(args.epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            loss = criterion(model(images), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
    results["DataLoader"] = (time.perf_counter() - start, evaluate(model, test_loader, criterion, device)[1])

    print("\nmethod           | time (s) | test accuracy")
    for name, (secs, acc) in results.items():
        print(f"{name:<16} | {secs:8.2f} | {acc:.2%}")
    return results


if __name__ == "__main__":
    main()
