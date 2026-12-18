# 14 · CNN on CIFAR-10

<div dir="rtl">

### شبكة CNN على CIFAR-10

**الوصف:** يقوم هذا المشروع بتدريب شبكة عصبية التفافية (CNN) لتصنيف الصور من مجموعة بيانات CIFAR-10، والتي تحتوي على 60,000 صورة ملونة موزعة على 10 فئات مثل الطائرة، السيارة، الكلب، والضفدع.

**الهدف:** بناء وتدريب شبكة CNN على CIFAR-10 لتصنيف الصور متعددة الفئات.

</div>

## Overview

A VGG-style CNN (3 blocks of Conv-BN-ReLU ×2 + MaxPool) with data augmentation, AdamW,
a one-cycle learning-rate schedule and label smoothing. Reaches ~85% in 20 epochs on a GPU
(the original 2-layer CNN plateaued around 70%).

| | |
|---|---|
| **Dataset** | CIFAR-10 (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/14-cnn-cifar10/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/14-cnn-cifar10/main.py                 # full run with default settings
python projects/14-cnn-cifar10/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/14-cnn-cifar10/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
