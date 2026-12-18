"""27 · EfficientNet-B0 on a custom dataset.

Transfer learning on *your own* images. Organise them like this (one folder per class)::

    data/custom/train/<class_name>/*.jpg
    data/custom/test/<class_name>/*.jpg      # optional — otherwise 20% of train is used

The script builds the classifier for however many classes it finds, trains the head
(or the whole network with ``--fine-tune``), prints a per-class report and saves the model
together with its class names so it can be reused for prediction.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torch.utils.data import Subset
from torchvision import datasets, models

from ptlab import base_parser, fit, make_loaders, predict_all, save_checkpoint, setup
from ptlab.metrics import classification_report, confusion_matrix
from ptlab.transfer import add_transfer_args, freeze_backbone, imagenet_transforms, resolve


def load_data(args, size: int):
    train_tf, test_tf = imagenet_transforms(size)
    if args.smoke:
        fake = dict(image_size=(3, size, size), num_classes=3)
        train = datasets.FakeData(48, transform=train_tf, **fake)
        return train, datasets.FakeData(24, transform=test_tf, **fake), ["class_a", "class_b", "class_c"]

    root = args.data_dir / "custom"
    if not (root / "train").exists():
        raise SystemExit(f"No dataset found. Create {root / 'train' / '<class_name>'} folders — see the README.")
    train = datasets.ImageFolder(root / "train", train_tf)
    if (root / "test").exists():
        return train, datasets.ImageFolder(root / "test", test_tf), train.classes

    # hold out 20% of the training images, evaluated *without* augmentation
    plain = datasets.ImageFolder(root / "train", test_tf)
    perm = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed)).tolist()
    n_test = max(1, len(perm) // 5)
    return Subset(train, perm[n_test:]), Subset(plain, perm[:n_test]), train.classes


def build_model(n_classes: int, pretrained: bool, fine_tune: bool) -> nn.Module:
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    if pretrained and not fine_tune:
        freeze_backbone(model, model.classifier)
    return model


def main(argv=None):
    args = add_transfer_args(base_parser(__doc__, epochs=10, batch_size=32, lr=1e-3)).parse_args(argv)
    device, out = setup(args, "27-efficientnet-custom")
    pretrained, size = resolve(args)
    train, test, classes = load_data(args, size)
    print(f"{len(classes)} classes: {', '.join(classes)}")
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers, test_batch_size=64)

    model = build_model(len(classes), pretrained, args.fine_tune)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    history = fit(model, train_loader, test_loader, nn.CrossEntropyLoss(label_smoothing=0.1), optimizer, device,
                  args.epochs, amp=True)  # fmt: skip

    preds, labels = predict_all(model, test_loader, device)
    print(classification_report(confusion_matrix(preds, labels, len(classes)), classes)[0])
    save_checkpoint(model, out / "efficientnet_b0.pt", classes=classes, img_size=size)
    history.plot(out / "history.png", args.show)
    return history


if __name__ == "__main__":
    main()
