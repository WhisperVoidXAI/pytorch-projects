"""Helpers shared by the transfer-learning projects (24–27)."""

from __future__ import annotations

import argparse

from torch import nn
from torchvision import transforms

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def add_transfer_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--no-pretrained", action="store_true", help="train from random weights")
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="also train the backbone (default: freeze it and train only the new head)",
    )
    parser.add_argument("--img-size", type=int, default=224)
    return parser


def resolve(args: argparse.Namespace) -> tuple[bool, int]:
    """Smoke runs never download weights and use small images to stay fast."""
    pretrained = not args.no_pretrained and not args.smoke
    return pretrained, 64 if args.smoke else args.img_size


def imagenet_transforms(img_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    train = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), norm,
    ])  # fmt: skip
    test = transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), norm])
    return train, test


def freeze_backbone(model: nn.Module, head: nn.Module) -> None:
    """Freeze every parameter except the classification head."""
    for p in model.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = True
