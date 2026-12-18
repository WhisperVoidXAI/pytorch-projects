"""26 · MobileNetV2 for mobile inference.

Fine-tunes a pretrained MobileNetV2 head on CIFAR-10, then prepares it for deployment:

* exports a ``torch.export`` program (.pt2) and, if ``onnx`` is installed, an ONNX file,
* applies dynamic int8 quantisation to the linear layers,
* compares file size and CPU latency of the FP32 and quantised models.
"""

import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import models

from ptlab import base_parser, fit, image_datasets, make_loaders, setup
from ptlab.transfer import add_transfer_args, freeze_backbone, imagenet_transforms, resolve


def build_model(n_classes: int, pretrained: bool, fine_tune: bool) -> nn.Module:
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
    model.classifier[1] = nn.Linear(model.last_channel, n_classes)
    if pretrained and not fine_tune:
        freeze_backbone(model, model.classifier)
    return model


def size_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


@torch.no_grad()
def latency_ms(model: nn.Module, size: int, runs: int = 20) -> float:
    model.eval()
    x = torch.randn(1, 3, size, size)
    for _ in range(3):
        model(x)
    start = time.perf_counter()
    for _ in range(runs):
        model(x)
    return (time.perf_counter() - start) / runs * 1000


def main(argv=None) -> dict:
    args = add_transfer_args(base_parser(__doc__, epochs=3, lr=1e-3)).parse_args(argv)
    device, out = setup(args, "26-mobilenetv2")
    pretrained, size = resolve(args)
    train_tf, test_tf = imagenet_transforms(size)
    train, test, _ = image_datasets("CIFAR10", args.data_dir, train_tf, test_tf, smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers, test_batch_size=256)

    model = build_model(10, pretrained, args.fine_tune)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    history = fit(model, train_loader, test_loader, nn.CrossEntropyLoss(), optimizer, device, args.epochs, amp=True)

    model = model.cpu().eval()
    example = torch.randn(1, 3, size, size)
    torch.export.save(torch.export.export(model, (example,)), str(out / "mobilenetv2.pt2"))
    try:
        torch.onnx.export(
            model,
            example,
            str(out / "mobilenetv2.onnx"),
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}},
            dynamo=False,
        )
    except Exception as exc:  # onnx is optional
        print(f"ONNX export skipped: {exc.__class__.__name__}: {exc}")

    quantized = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    report = {
        "accuracy": history.val_acc[-1],
        "fp32_mb": size_mb(model), "int8_mb": size_mb(quantized),
        "fp32_ms": latency_ms(model, size), "int8_ms": latency_ms(quantized, size),
    }  # fmt: skip
    print(
        f"\n          size (MB) | CPU latency (ms)\nFP32     {report['fp32_mb']:9.2f} | {report['fp32_ms']:8.1f}"
        f"\nint8 dyn {report['int8_mb']:9.2f} | {report['int8_ms']:8.1f}"
    )
    print(f"exported models are in {out}")
    return report


if __name__ == "__main__":
    main()
