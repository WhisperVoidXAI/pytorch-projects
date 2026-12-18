# 22 · AlexNet from scratch (Krizhevsky et al., 2012) on CIFAR-10

<div dir="rtl">

### إعادة إنشاء AlexNet من الصفر

**الوصف:** يعيد هذا المشروع إنشاء AlexNet، وهي شبكة عصبية تلافيفية عميقة (CNN) فازت بمنافسة ImageNet لعام 2012 وأطلقت ثورة التعلم العميق في رؤية الكمبيوتر.

**الهدف:** تنفيذ بنية AlexNet وتدريبها على مجموعة بيانات CIFAR-10 (بعد إعادة تغيير حجم الصور إلى 224×224).

</div>

## Overview

Five convolutional layers and three fully-connected layers with Dropout, as in the paper.
An ``AdaptiveAvgPool2d((6, 6))`` before the classifier (as in torchvision) lets the network
accept any input size. CIFAR-10 images are upscaled (default 224 px; ``--img-size 128`` is
much faster on modest GPUs).

| | |
|---|---|
| **Dataset** | CIFAR-10 (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/22-alexnet/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/22-alexnet-from-scratch/main.py                 # full run with default settings
python projects/22-alexnet-from-scratch/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/22-alexnet-from-scratch/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show` · project-specific: `--img-size`
