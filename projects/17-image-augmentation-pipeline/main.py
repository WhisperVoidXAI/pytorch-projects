"""17 · Image augmentation pipeline (CIFAR-10).

Builds a torchvision augmentation pipeline and visualises what each transform does to the
*same* images: the original, each augmentation on its own, and the full pipeline applied
several times. Figures are saved to ``outputs/17-augmentation``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torchvision import transforms
from torchvision.utils import make_grid

from ptlab import base_parser, image_datasets, setup

AUGMENTATIONS = {
    "horizontal flip": transforms.RandomHorizontalFlip(p=1.0),
    "rotation ±20°": transforms.RandomRotation(20),
    "colour jitter": transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
    "random resized crop": transforms.RandomResizedCrop(32, scale=(0.6, 1.0)),
    "random erasing": transforms.Compose(
        [transforms.ToTensor(), transforms.RandomErasing(p=1.0), transforms.ToPILImage()]
    ),
}

PIPELINE = transforms.Compose([
    transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
])  # fmt: skip


def main(argv=None) -> list[Path]:
    parser = base_parser(__doc__)
    parser.add_argument("--n-images", type=int, default=6)
    args = parser.parse_args(argv)
    _, out = setup(args, "17-augmentation")
    import matplotlib.pyplot as plt

    # transform=None returns PIL images so each augmentation can be applied separately
    train, _, classes = image_datasets("CIFAR10", args.data_dir, transforms.Lambda(lambda x: x), smoke=args.smoke)
    samples = [train[i] for i in range(args.n_images)]
    to_tensor = transforms.ToTensor()

    rows = {"original": [to_tensor(img) for img, _ in samples]}
    for name, aug in AUGMENTATIONS.items():
        rows[name] = [to_tensor(aug(img)) for img, _ in samples]

    fig, axes = plt.subplots(len(rows), 1, figsize=(args.n_images * 1.6, len(rows) * 1.8))
    for ax, (name, imgs) in zip(axes, rows.items(), strict=True):
        ax.imshow(make_grid(torch.stack(imgs), nrow=args.n_images, padding=2).permute(1, 2, 0))
        ax.set_title(name, loc="left", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    each = out / "each_augmentation.png"
    fig.savefig(each, dpi=120)
    plt.close(fig)

    img, label = samples[0]
    variants = torch.stack([PIPELINE(img) for _ in range(16)])
    plt.figure(figsize=(6, 6))
    plt.imshow(make_grid(variants, nrow=4).permute(1, 2, 0))
    plt.title(f"16 random augmentations of one '{classes[label]}' image")
    plt.axis("off")
    full = out / "full_pipeline.png"
    plt.savefig(full, dpi=120, bbox_inches="tight")
    if args.show:
        plt.show()
    plt.close()
    print(f"saved {each} and {full}")
    return [each, full]


if __name__ == "__main__":
    main()
