"""30 · Visualizing feature maps in a CNN.

Trains a small CNN on CIFAR-10 for a few epochs (feature maps of an *untrained* network are
just noise — the original version visualised a random model), then uses forward hooks to
capture the activations of every convolution layer for one test image and plots them, along
with the learned first-layer filters.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms

from ptlab import base_parser, fit, image_datasets, make_loaders, setup

CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


class FeatureCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10))

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        return self.head(x)


def capture_feature_maps(model: nn.Module, image: torch.Tensor) -> dict[str, torch.Tensor]:
    maps, handles = {}, []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            handles.append(
                module.register_forward_hook(
                    lambda m, i, o, name=name: maps.__setitem__(name, torch.relu(o).detach().cpu())
                )
            )
    model.eval()
    with torch.no_grad():
        model(image)
    for h in handles:
        h.remove()
    return maps


def main(argv=None) -> dict:
    args = base_parser(__doc__, epochs=3, batch_size=128).parse_args(argv)
    device, out = setup(args, "30-feature-maps")
    import matplotlib.pyplot as plt

    norm = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    tf = transforms.Compose([transforms.ToTensor(), norm])
    train, test, classes = image_datasets("CIFAR10", args.data_dir, tf, smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers)

    model = FeatureCNN()
    fit(
        model,
        train_loader,
        test_loader,
        nn.CrossEntropyLoss(),
        torch.optim.Adam(model.parameters(), lr=args.lr),
        device,
        args.epochs,
    )

    image, label = test[0]
    maps = capture_feature_maps(model, image.unsqueeze(0).to(device))
    mean, std = torch.tensor(CIFAR_MEAN).view(3, 1, 1), torch.tensor(CIFAR_STD).view(3, 1, 1)

    n_show = 8
    fig, axes = plt.subplots(len(maps) + 1, n_show, figsize=(n_show * 1.6, (len(maps) + 1) * 1.8))
    axes[0, 0].imshow((image * std + mean).clamp(0, 1).permute(1, 2, 0))
    axes[0, 0].set_title(f"input: {classes[label]}", fontsize=9)
    filters = model.conv1.weight.detach().cpu()
    for i in range(1, n_show):
        f = filters[i - 1]
        axes[0, i].imshow(((f - f.min()) / (f.max() - f.min() + 1e-8)).permute(1, 2, 0))
        axes[0, i].set_title(f"conv1 filter {i}", fontsize=8)
    for row, (name, fmap) in enumerate(maps.items(), start=1):
        for i in range(n_show):
            axes[row, i].imshow(fmap[0, i], cmap="viridis")
            if i == 0:
                axes[row, i].set_title(f"{name}: {tuple(fmap.shape[1:])}", fontsize=8, loc="left")
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "feature_maps.png", dpi=120)
    if args.show:
        plt.show()
    plt.close(fig)
    print(f"saved {out / 'feature_maps.png'}")
    return {name: tuple(m.shape) for name, m in maps.items()}


if __name__ == "__main__":
    main()
