"""08 · Monitoring gradients with backward hooks.

Registers ``register_full_backward_hook`` on every Linear layer (the old ``register_backward_hook``
is deprecated and can report wrong gradients) plus tensor hooks on the weights, records the
gradient norm of each layer at every step, and plots how gradients flow through a deep MLP —
with Sigmoid (vanishing gradients) versus ReLU.
"""

import sys
import warnings
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn

from ptlab import base_parser, setup

# the inputs of the first layer do not require grad, which is expected here
warnings.filterwarnings("ignore", message="Full backward hook is firing")


def deep_mlp(activation: type[nn.Module], depth: int = 8, width: int = 32) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(10, width), activation()]
    for _ in range(depth - 2):
        layers += [nn.Linear(width, width), activation()]
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


class GradientMonitor:
    """Collects gradient norms with hooks; remove() detaches every hook."""

    def __init__(self, model: nn.Module):
        self.output_grad_norms: dict[str, list[float]] = defaultdict(list)
        self.weight_grad_norms: dict[str, list[float]] = defaultdict(list)
        self.handles = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                self.handles.append(module.register_full_backward_hook(self._module_hook(name)))
                self.handles.append(module.weight.register_hook(self._tensor_hook(name)))

    def _module_hook(self, name):
        def hook(module, grad_input, grad_output):
            self.output_grad_norms[name].append(grad_output[0].norm().item())

        return hook

    def _tensor_hook(self, name):
        def hook(grad):
            self.weight_grad_norms[name].append(grad.norm().item())

        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def run(activation, steps, lr) -> dict[str, float]:
    torch.manual_seed(0)
    model = deep_mlp(activation)
    monitor = GradientMonitor(model)
    x, y = torch.randn(256, 10), torch.randn(256, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = nn.functional.mse_loss(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    monitor.remove()
    # hooks fire output → input during backward; sort by layer index so layer 1 is next to the input
    ordered = sorted(monitor.weight_grad_norms.items(), key=lambda kv: int(kv[0]))
    return {name: sum(v) / len(v) for name, v in ordered}


def main(argv=None) -> dict:
    args = base_parser(__doc__, epochs=50, lr=0.01).parse_args(argv)
    _, out = setup(args, "08-gradient-hooks")

    results = {act.__name__: run(act, args.epochs, args.lr) for act in (nn.Sigmoid, nn.ReLU)}
    for act, norms in results.items():
        print(f"\n{act}: mean weight-gradient norm per layer (input → output)")
        for name, value in norms.items():
            print(f"  layer {name:>3}: {value:.2e}")

    import matplotlib.pyplot as plt

    for act, norms in results.items():
        plt.semilogy(range(1, len(norms) + 1), list(norms.values()), "o-", label=act)
    plt.xlabel("layer (1 = closest to input)")
    plt.ylabel("mean |grad| (log scale)")
    plt.title("Gradient flow: Sigmoid vanishes, ReLU does not")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(out / "gradient_flow.png", dpi=120, bbox_inches="tight")
    plt.close()
    return results


if __name__ == "__main__":
    main()
