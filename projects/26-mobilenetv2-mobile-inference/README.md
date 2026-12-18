# 26 · MobileNetV2 for mobile inference

<div dir="rtl">

### MobileNetV2 للاستدلال على الأجهزة المحمولة

**الوصف:** يوضح هذا المشروع كيفية استخدام MobileNetV2، وهي شبكة عصبية التفافية خفيفة وفعالة مصممة للأجهزة المحمولة والأنظمة المدمجة. نقوم بتطبيق Transfer Learning على مجموعة بيانات CIFAR-10 باستخدام نموذج مُدرَّب مسبقًا.

**الهدف:** إجراء Fine-tuning لنموذج MobileNetV2 على CIFAR-10 لتمكين استدلال سريع وخفيف مناسب للأجهزة المحمولة.

</div>

## Overview

Fine-tunes a pretrained MobileNetV2 head on CIFAR-10, then prepares it for deployment:

* exports a ``torch.export`` program (.pt2) and, if ``onnx`` is installed, an ONNX file,
* applies dynamic int8 quantisation to the linear layers,
* compares file size and CPU latency of the FP32 and quantised models.

| | |
|---|---|
| **Dataset** | CIFAR-10 (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/26-mobilenetv2/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/26-mobilenetv2-mobile-inference/main.py                 # full run with default settings
python projects/26-mobilenetv2-mobile-inference/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/26-mobilenetv2-mobile-inference/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
