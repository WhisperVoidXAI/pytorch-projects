"""05 · Neural network with a custom activation (Swish).

Implements Swish, f(x) = x · sigmoid(βx), as an ``nn.Module`` with an optional learnable β,
checks it against PyTorch's built-in SiLU, and compares Swish vs ReLU on fitting a noisy sine wave.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ptlab import base_parser, setup


class Swish(nn.Module):
    def __init__(self, beta: float = 1.0, learnable: bool = False):
        super().__init__()
        beta_t = torch.tensor(float(beta))
        self.beta = nn.Parameter(beta_t) if learnable else beta_t

    def forward(self, x):
        return x * torch.sigmoid(self.beta * x)


def make_net(activation: type[nn.Module], **kwargs) -> nn.Module:
    return nn.Sequential(
        nn.Linear(1, 64), activation(**kwargs),
        nn.Linear(64, 64), activation(**kwargs),
        nn.Linear(64, 1),
    )  # fmt: skip


def train(model, loader, x, y, epochs, lr) -> float:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for xb, yb in loader:
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        return criterion(model(x), y).item()


def main(argv=None) -> dict:
    args = base_parser(__doc__, epochs=200, batch_size=32, lr=0.01).parse_args(argv)
    _, out = setup(args, "05-swish")

    z = torch.linspace(-4, 4, 50)
    assert torch.allclose(Swish()(z), nn.SiLU()(z), atol=1e-6), "Swish(β=1) must equal SiLU"
    print("✓ Swish(β=1) matches torch.nn.SiLU")

    x = torch.linspace(-3, 3, 300).unsqueeze(1)
    y = torch.sin(2 * x) + 0.1 * torch.randn_like(x)
    loader = DataLoader(TensorDataset(x, y), batch_size=args.batch_size, shuffle=True)

    results = {}
    for name, net in [("ReLU", make_net(nn.ReLU)), ("Swish", make_net(Swish)),
                      ("Swish (learnable β)", make_net(Swish, learnable=True))]:  # fmt: skip
        torch.manual_seed(args.seed)
        results[name] = train(net, loader, x, y, args.epochs, args.lr)
        print(f"{name:<20} final MSE {results[name]:.4f}")

    import matplotlib.pyplot as plt

    plt.plot(z, nn.ReLU()(z), label="ReLU")
    plt.plot(z, Swish()(z), label="Swish β=1")
    plt.plot(z, Swish(beta=5)(z), label="Swish β=5")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.title("Activation functions")
    plt.savefig(out / "activations.png", dpi=120)
    plt.close()
    return results


if __name__ == "__main__":
    main()
