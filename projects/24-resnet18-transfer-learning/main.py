"""24 · ResNet-18 transfer learning on CIFAR-10.

Loads ImageNet weights with the modern ``weights=`` API (``pretrained=True`` is deprecated),
replaces the final layer with a 10-class head and trains only that head (feature extraction).
Add ``--fine-tune`` to train the whole network with a lower learning rate for the backbone.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import models

from ptlab import base_parser, count_parameters, fit, image_datasets, make_loaders, setup
from ptlab.transfer import add_transfer_args, freeze_backbone, imagenet_transforms, resolve


def build_model(n_classes: int, pretrained: bool, fine_tune: bool) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    if pretrained and not fine_tune:
        freeze_backbone(model, model.fc)
    return model


def main(argv=None):
    args = add_transfer_args(base_parser(__doc__, epochs=3, lr=1e-3)).parse_args(argv)
    device, out = setup(args, "24-resnet18-transfer")
    pretrained, size = resolve(args)
    train_tf, test_tf = imagenet_transforms(size)
    train, test, _ = image_datasets("CIFAR10", args.data_dir, train_tf, test_tf, smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers, test_batch_size=256)

    model = build_model(10, pretrained, args.fine_tune)
    print(f"trainable parameters: {count_parameters(model):,} of {count_parameters(model, False):,}")
    head = list(model.fc.parameters())
    backbone = [p for n, p in model.named_parameters() if not n.startswith("fc.") and p.requires_grad]
    optimizer = torch.optim.Adam([{"params": head, "lr": args.lr}, {"params": backbone, "lr": args.lr / 10}])
    history = fit(model, train_loader, test_loader, nn.CrossEntropyLoss(), optimizer, device, args.epochs,
                  amp=True, checkpoint=out / "best.pt")  # fmt: skip
    history.plot(out / "history.png", args.show)
    print(f"best test accuracy: {history.best_val_acc:.2%}")
    return history


if __name__ == "__main__":
    main()
