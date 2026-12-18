"""02 · Logistic regression classifier.

Binary classification of two overlapping 2-D Gaussian clusters with a single linear layer.
Uses ``BCEWithLogitsLoss`` (numerically stabler than Sigmoid + BCELoss), a train/test split,
and plots the learned decision boundary.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn

from ptlab import base_parser, setup


def make_data(n: int = 400) -> tuple[torch.Tensor, torch.Tensor]:
    half = n // 2
    a = torch.randn(half, 2) + torch.tensor([-1.5, -1.0])
    b = torch.randn(half, 2) + torch.tensor([1.5, 1.0])
    x = torch.cat([a, b])
    y = torch.cat([torch.zeros(half), torch.ones(half)]).unsqueeze(1)
    perm = torch.randperm(n)
    return x[perm], y[perm]


class LogisticRegression(nn.Module):
    def __init__(self, in_features: int = 2):
        super().__init__()
        self.linear = nn.Linear(in_features, 1)

    def forward(self, x):
        return self.linear(x)  # raw logits; sigmoid is applied inside the loss / at prediction time


def plot_boundary(model, x, y, path: Path, show: bool) -> None:
    import matplotlib.pyplot as plt

    w, b = model.linear.weight.detach()[0], model.linear.bias.item()
    xs = torch.linspace(x[:, 0].min(), x[:, 0].max(), 50)
    plt.figure(figsize=(6, 5))
    plt.scatter(x[:, 0], x[:, 1], c=y.view(-1), cmap="coolwarm", s=12, alpha=0.7)
    plt.plot(xs, -(w[0] * xs + b) / w[1], "k--", label="decision boundary")
    plt.legend()
    plt.title("Logistic regression")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def main(argv=None) -> float:
    args = base_parser(__doc__, epochs=300, lr=0.1).parse_args(argv)
    _, out = setup(args, "02-logistic-regression")

    x, y = make_data()
    split = int(0.8 * len(x))
    x_train, y_train, x_test, y_test = x[:split], y[:split], x[split:], y[split:]

    model = LogisticRegression()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        loss = criterion(model(x_train), y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % max(1, args.epochs // 5) == 0:
            print(f"epoch {epoch:>4} | loss {loss.item():.4f}")

    with torch.no_grad():
        acc = ((torch.sigmoid(model(x_test)) > 0.5).float() == y_test).float().mean().item()
    print(f"\ntest accuracy: {acc:.2%}")
    plot_boundary(model, x, y, out / "decision_boundary.png", args.show)
    return acc


if __name__ == "__main__":
    main()
