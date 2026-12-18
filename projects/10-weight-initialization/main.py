"""10 · Weight initialization.

Compares initialization schemes on a deep ReLU MLP (Fashion-MNIST): constant (all weights equal,
so neurons never become different), small random normal, Xavier/Glorot and Kaiming/He.
Prints the activation standard deviation per layer at initialization and the accuracy reached.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms

from ptlab import base_parser, fit, image_datasets, make_loaders, setup

SCHEMES = {
    "constant": lambda w: nn.init.constant_(w, 0.01),
    "normal(0, 0.01)": lambda w: nn.init.normal_(w, 0.0, 0.01),
    "xavier": nn.init.xavier_uniform_,
    "kaiming": lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu"),
}


def deep_mlp(depth: int = 6) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Flatten(), nn.Linear(784, 256), nn.ReLU()]
    for _ in range(depth - 2):
        layers += [nn.Linear(256, 256), nn.ReLU()]
    layers.append(nn.Linear(256, 10))
    return nn.Sequential(*layers)


def init_weights(model: nn.Module, scheme) -> nn.Module:
    for m in model.modules():
        if isinstance(m, nn.Linear):
            scheme(m.weight)
            nn.init.zeros_(m.bias)
    return model


@torch.no_grad()
def activation_stds(model: nn.Sequential, x: torch.Tensor) -> list[float]:
    stds = []
    for layer in model:
        x = layer(x)
        if isinstance(layer, nn.ReLU):
            stds.append(x.std().item())
    return stds


def main(argv=None) -> dict:
    args = base_parser(__doc__, epochs=3).parse_args(argv)
    device, out = setup(args, "10-weight-init")
    train, test, _ = image_datasets("FashionMNIST", args.data_dir, transforms.ToTensor(), smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers)
    probe = next(iter(train_loader))[0]

    results = {}
    for name, scheme in SCHEMES.items():
        torch.manual_seed(args.seed)
        model = init_weights(deep_mlp(), scheme)
        stds = activation_stds(model, probe)
        h = fit(
            model,
            train_loader,
            test_loader,
            nn.CrossEntropyLoss(),
            torch.optim.Adam(model.parameters(), lr=args.lr),
            device,
            args.epochs,
        )
        results[name] = h.val_acc[-1]
        print(f"{name:<16} activation std per layer: {' '.join(f'{s:.3f}' for s in stds)}")

    print("\nscheme           | test accuracy")
    for name, acc in results.items():
        print(f"{name:<16} | {acc:.2%}")
    return results


if __name__ == "__main__":
    main()
