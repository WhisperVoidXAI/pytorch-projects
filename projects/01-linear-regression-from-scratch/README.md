# 01 · Linear regression from scratch

<div dir="rtl">

### الانحدار الخطي من الصفر (Linear Regression from Scratch)

**الوصف:** في هذا المشروع، ستقوم بتنفيذ الانحدار الخطي باستخدام PyTorch بدون الاعتماد على التجريدات عالية المستوى. يساعد هذا على فهم كيفية عمل التنسورات (Tensors)، التدرجات (Gradients)، وخوارزميات التحسين (Optimization) من الداخل.

**الهدف:** ملاءمة خط المعادلة y=wx+by = wx + by=wx+b للبيانات باستخدام تنسورات PyTorch وخوارزمية هبوط التدرج (Gradient Descent).

</div>

## Overview

Learns y = 2x + 1 from noisy samples twice: once with hand-written gradient descent on raw
tensors (autograd only), and once with ``nn.Linear`` + ``torch.optim.SGD`` — then compares both.

| | |
|---|---|
| **Dataset** | Generated in code |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/01-linear-regression/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/01-linear-regression-from-scratch/main.py                 # full run with default settings
python projects/01-linear-regression-from-scratch/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/01-linear-regression-from-scratch/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
