"""25 · Inception network (GoogLeNet) on CIFAR-10.

Part 1 implements an Inception module from scratch (1×1, 3×3, 5×5 and pooling branches
concatenated along the channel axis) and checks its output shape.
Part 2 fine-tunes torchvision's pretrained GoogLeNet on CIFAR-10 with a new 10-class head.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import models

from ptlab import base_parser, count_parameters, fit, image_datasets, make_loaders, setup
from ptlab.transfer import add_transfer_args, freeze_backbone, imagenet_transforms, resolve


def conv_bn(cin: int, cout: int, k: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))


class InceptionModule(nn.Module):
    """Four parallel branches whose outputs are concatenated (Szegedy et al., 2014)."""

    def __init__(self, cin: int, c1: int, c3_reduce: int, c3: int, c5_reduce: int, c5: int, pool_proj: int):
        super().__init__()
        self.branch1 = conv_bn(cin, c1, 1)
        self.branch3 = nn.Sequential(conv_bn(cin, c3_reduce, 1), conv_bn(c3_reduce, c3, 3))
        self.branch5 = nn.Sequential(conv_bn(cin, c5_reduce, 1), conv_bn(c5_reduce, c5, 5))
        self.branch_pool = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1), conv_bn(cin, pool_proj, 1))
        self.out_channels = c1 + c3 + c5 + pool_proj

    def forward(self, x):
        return torch.cat([self.branch1(x), self.branch3(x), self.branch5(x), self.branch_pool(x)], dim=1)


def build_model(n_classes: int, pretrained: bool, fine_tune: bool) -> nn.Module:
    if pretrained:
        # aux_logits must stay True while loading the official weights; they are disabled right after
        model = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT)
    else:
        model = models.googlenet(weights=None, aux_logits=False, init_weights=True)
    model.aux_logits, model.aux1, model.aux2 = False, None, None  # single output in train and eval mode
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    if pretrained and not fine_tune:
        freeze_backbone(model, model.fc)
    return model


def main(argv=None):
    args = add_transfer_args(base_parser(__doc__, epochs=3, lr=1e-3)).parse_args(argv)
    device, out = setup(args, "25-googlenet")

    block = InceptionModule(192, 64, 96, 128, 16, 32, 32)  # "inception 3a" from the paper
    y = block(torch.randn(2, 192, 28, 28))
    assert y.shape == (2, 256, 28, 28), y.shape
    print(f"✓ Inception module from scratch: 192 → {block.out_channels} channels, output {tuple(y.shape)}")

    pretrained, size = resolve(args)
    train_tf, test_tf = imagenet_transforms(size)
    train, test, _ = image_datasets("CIFAR10", args.data_dir, train_tf, test_tf, smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers, test_batch_size=256)

    model = build_model(10, pretrained, args.fine_tune)
    print(f"trainable parameters: {count_parameters(model):,}")
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    history = fit(model, train_loader, test_loader, nn.CrossEntropyLoss(), optimizer, device, args.epochs,
                  amp=True, checkpoint=out / "best.pt")  # fmt: skip
    history.plot(out / "history.png", args.show)
    print(f"best test accuracy: {history.best_val_acc:.2%}")
    return history


if __name__ == "__main__":
    main()
