"""01 · Linear regression from scratch.

Learns y = 2x + 1 from noisy samples twice: once with hand-written gradient descent on raw
tensors (autograd only), and once with ``nn.Linear`` + ``torch.optim.SGD`` — then compares both.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # make `ptlab` importable

import torch
from torch import nn

from ptlab import base_parser, setup

TRUE_W, TRUE_B = 2.0, 1.0


def make_data(n: int = 200, noise: float = 0.3) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.linspace(-5, 5, n).unsqueeze(1)
    y = TRUE_W * x + TRUE_B + noise * torch.randn_like(x)
    return x, y


def train_manual(x, y, lr: float, epochs: int) -> tuple[float, float]:
    """Gradient descent written by hand: only autograd, no nn.Module or optimizer."""
    w = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    for _ in range(epochs):
        loss = ((x * w + b - y) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
            w.grad.zero_()
            b.grad.zero_()
    return w.item(), b.item()


def train_module(x, y, lr: float, epochs: int, log_every: int) -> tuple[float, float]:
    model = nn.Linear(1, 1)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        loss = criterion(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % log_every == 0:
            print(f"epoch {epoch:>4} | MSE {loss.item():.4f}")
    return model.weight.item(), model.bias.item()


def main(argv=None) -> dict:
    args = base_parser(__doc__, epochs=500, lr=0.02).parse_args(argv)
    setup(args, "01-linear-regression")
    x, y = make_data()

    w1, b1 = train_manual(x, y, args.lr, args.epochs)
    w2, b2 = train_module(x, y, args.lr, args.epochs, log_every=max(1, args.epochs // 5))

    print(f"\ntrue       : w={TRUE_W:.3f}  b={TRUE_B:.3f}")
    print(f"manual GD  : w={w1:.3f}  b={b1:.3f}")
    print(f"nn.Linear  : w={w2:.3f}  b={b2:.3f}")
    return {"manual": (w1, b1), "module": (w2, b2)}


if __name__ == "__main__":
    main()
