"""12 · XOR neural network.

XOR is not linearly separable, so a single layer cannot learn it. This project proves that:
a linear model gets stuck at 50–75% accuracy, while one hidden layer solves it perfectly.
It also plots the non-linear decision surface the network learns.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn

from ptlab import base_parser, setup

X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
Y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])


def train(model: nn.Module, epochs: int, lr: float) -> float:
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        loss = criterion(model(X), Y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return ((model(X) > 0).float() == Y).float().mean().item()


def main(argv=None) -> dict:
    args = base_parser(__doc__, epochs=2000, lr=0.05).parse_args(argv)
    _, out = setup(args, "12-xor")

    linear = nn.Linear(2, 1)
    hidden = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
    results = {"linear (no hidden layer)": train(linear, args.epochs, args.lr),
               "MLP (1 hidden layer)": train(hidden, args.epochs, args.lr)}  # fmt: skip
    for name, acc in results.items():
        print(f"{name:<26} accuracy {acc:.0%}")

    with torch.no_grad():
        probs = torch.sigmoid(hidden(X)).view(-1)
    print("\n x1 x2 | target | P(1)")
    for (a, b), t, p in zip(X.tolist(), Y.view(-1).tolist(), probs.tolist(), strict=True):
        print(f"  {a:.0f}  {b:.0f} |   {t:.0f}    | {p:.3f}")

    import matplotlib.pyplot as plt

    g = torch.linspace(-0.5, 1.5, 200)
    gx, gy = torch.meshgrid(g, g, indexing="xy")
    with torch.no_grad():
        z = torch.sigmoid(hidden(torch.stack([gx.ravel(), gy.ravel()], 1))).view(200, 200)
    plt.contourf(gx, gy, z, levels=20, cmap="coolwarm", alpha=0.8)
    plt.scatter(X[:, 0], X[:, 1], c=Y.view(-1), cmap="coolwarm", edgecolors="k", s=150)
    plt.title("XOR decision surface learned by the MLP")
    plt.savefig(out / "xor_surface.png", dpi=120, bbox_inches="tight")
    plt.close()
    return results


if __name__ == "__main__":
    main()
