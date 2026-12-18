# 24 · ResNet-18 transfer learning on CIFAR-10

<div dir="rtl">

### ResNet-18 باستخدام Transfer Learning

**الوصف:** يستخدم هذا المشروع نموذج ResNet-18 المدرَّب مسبقًا من مكتبة torchvision.models ويقوم بعملية Fine-Tuning له على مجموعة بيانات CIFAR-10.يسمح التعلم بالنقل (Transfer Learning) بالاستفادة من التدريب على مجموعات بيانات كبيرة (مثل ImageNet) لتحسين الأداء على مجموعات بيانات أصغر.

**الهدف:** استخدام ResNet-18 المدرَّب مسبقًا على ImageNet لتصنيف صور CIFAR-10.

</div>

## Overview

Loads ImageNet weights with the modern ``weights=`` API (``pretrained=True`` is deprecated),
replaces the final layer with a 10-class head and trains only that head (feature extraction).
Add ``--fine-tune`` to train the whole network with a lower learning rate for the backbone.

| | |
|---|---|
| **Dataset** | CIFAR-10 (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/24-resnet18-transfer/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/24-resnet18-transfer-learning/main.py                 # full run with default settings
python projects/24-resnet18-transfer-learning/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/24-resnet18-transfer-learning/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
