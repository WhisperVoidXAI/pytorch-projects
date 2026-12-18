"""06 · Softmax classifier on Fashion-MNIST.

Multinomial logistic regression: a single linear layer from 784 pixels to 10 logits.
``CrossEntropyLoss`` applies log-softmax internally; softmax is applied explicitly only to
show class probabilities for a few test images.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms

from ptlab import base_parser, fit, image_datasets, make_loaders, setup


class SoftmaxClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(28 * 28, 10)

    def forward(self, x):
        return self.linear(x.flatten(1))


def main(argv=None):
    args = base_parser(__doc__, epochs=5, lr=0.1).parse_args(argv)
    device, out = setup(args, "06-softmax-fashion-mnist")
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    train, test, classes = image_datasets("FashionMNIST", args.data_dir, tf, smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers)

    model = SoftmaxClassifier()
    history = fit(
        model,
        train_loader,
        test_loader,
        nn.CrossEntropyLoss(),
        torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9),
        device,
        args.epochs,
    )

    images, labels = next(iter(test_loader))
    with torch.no_grad():
        probs = torch.softmax(model(images[:5].to(device)), dim=1).cpu()
    for p, label in zip(probs, labels[:5], strict=True):
        top = int(p.argmax())
        print(f"true={classes[label]:<12} predicted={classes[top]:<12} p={p[top]:.2f}")

    history.plot(out / "history.png", args.show)
    print(f"best test accuracy: {history.best_val_acc:.2%}")
    return history


if __name__ == "__main__":
    main()
