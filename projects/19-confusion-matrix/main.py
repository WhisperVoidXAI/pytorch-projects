"""19 · Confusion matrix visualization (Fashion-MNIST).

Trains a classifier first — the original version built the confusion matrix from an
*untrained* model, so it showed random predictions — then plots a normalised confusion matrix,
prints per-class precision/recall/F1 and lists the most frequently confused class pairs.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms

from ptlab import base_parser, fit, image_datasets, make_loaders, predict_all, setup
from ptlab.metrics import classification_report, confusion_matrix, plot_confusion_matrix


class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10),
        )  # fmt: skip

    def forward(self, x):
        return self.net(x)


def main(argv=None):
    args = base_parser(__doc__, epochs=5).parse_args(argv)
    device, out = setup(args, "19-confusion-matrix")
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    train, test, classes = image_datasets("FashionMNIST", args.data_dir, tf, smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers)

    model = FashionCNN()
    fit(
        model,
        train_loader,
        test_loader,
        nn.CrossEntropyLoss(),
        torch.optim.Adam(model.parameters(), lr=args.lr),
        device,
        args.epochs,
    )
    preds, labels = predict_all(model, test_loader, device)
    labels_idx = list(range(len(classes)))

    cm = confusion_matrix(preds, labels, len(classes))
    print(classification_report(cm, classes)[0])

    pairs = [(int(cm[i, j]), classes[i], classes[j]) for i in labels_idx for j in labels_idx if i != j]
    print("most confused pairs (true → predicted):")
    for count, true, pred in sorted(pairs, reverse=True)[:5]:
        print(f"  {true:>12} → {pred:<12} {count} times")

    plot_confusion_matrix(
        cm,
        classes,
        out / "confusion_matrix.png",
        show=args.show,
        title="Fashion-MNIST confusion matrix (row-normalised)",
    )
    return cm


if __name__ == "__main__":
    main()
