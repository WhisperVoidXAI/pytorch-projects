# 16 · PyTorch Lightning "hello world" on MNIST

<div dir="rtl">

### PyTorch Lightning Hello World

**الوصف:** يقدم هذا المشروع مكتبة PyTorch Lightning — وهي غلاف خفيف على PyTorch ينظم الكود بطريقة واضحة مع الاحتفاظ بالتحكم الكامل. ستقوم ببناء مصنف بسيط باستخدام LightningModule الخاص بـ Lightning.

**الهدف:** تدريب مصنف أرقام على مجموعة بيانات MNIST باستخدام PyTorch Lightning.

</div>

## Overview

The same MNIST classifier as project 03, organised as a ``LightningModule`` + ``LightningDataModule``.
Lightning handles the device, the loops, logging, checkpointing and early stopping.

| | |
|---|---|
| **Dataset** | MNIST (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/16-lightning/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/16-pytorch-lightning-mnist/main.py                 # full run with default settings
python projects/16-pytorch-lightning-mnist/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/16-pytorch-lightning-mnist/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
