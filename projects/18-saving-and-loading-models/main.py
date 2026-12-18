"""18 · Saving and loading models.

Covers the three formats you actually need, and verifies each one reproduces the same outputs:

1. ``state_dict`` only — the recommended way to share weights;
2. a full training checkpoint (model + optimizer + epoch) to *resume* training exactly;
3. ``torch.export`` (``.pt2``) — a self-contained graph that runs without the Python class definition
   (the successor of TorchScript, which recent PyTorch releases have removed).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn

from ptlab import base_parser, setup


class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x)


def train_steps(model, optimizer, x, y, steps) -> float:
    loss = torch.tensor(0.0)
    for _ in range(steps):
        loss = nn.functional.mse_loss(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


def main(argv=None) -> dict:
    args = base_parser(__doc__, epochs=50, lr=0.01).parse_args(argv)
    _, out = setup(args, "18-save-load")
    x, y = torch.randn(256, 10), torch.randn(256, 1)

    model = SimpleMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_steps(model, optimizer, x, y, args.epochs)
    model.eval()
    with torch.no_grad():
        reference = model(x)

    # 1) weights only
    weights = out / "simple_mlp_weights.pt"
    torch.save(model.state_dict(), weights)
    restored = SimpleMLP()
    restored.load_state_dict(torch.load(weights, weights_only=True))
    restored.eval()

    # 2) full checkpoint → resume training
    ckpt = out / "checkpoint.pt"
    torch.save({"epoch": args.epochs, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, ckpt)
    state = torch.load(ckpt, weights_only=True)
    resumed = SimpleMLP()
    resumed_opt = torch.optim.Adam(resumed.parameters(), lr=args.lr)
    resumed.load_state_dict(state["model"])
    resumed_opt.load_state_dict(state["optimizer"])

    # continuing from the checkpoint must match continuing the original run
    torch.manual_seed(0)
    loss_original = train_steps(model.train(), optimizer, x, y, 5)
    torch.manual_seed(0)
    loss_resumed = train_steps(resumed.train(), resumed_opt, x, y, 5)

    # 3) torch.export: a standalone program, loadable without the SimpleMLP class
    exported_path = out / "simple_mlp.pt2"
    torch.export.save(torch.export.export(restored, (x,)), str(exported_path))
    exported = torch.export.load(str(exported_path)).module()

    with torch.no_grad():
        checks = {
            "state_dict reload": torch.allclose(reference, restored(x)),
            "resume training": abs(loss_original - loss_resumed) < 1e-6,
            "torch.export (.pt2)": torch.allclose(reference, exported(x), atol=1e-6),
        }
    for name, ok in checks.items():
        print(f"{'✓' if ok else '✗'} {name}")
    print(f"files saved in {out}")
    if not all(checks.values()):
        raise SystemExit("A save/load check failed")
    return checks


if __name__ == "__main__":
    main()
