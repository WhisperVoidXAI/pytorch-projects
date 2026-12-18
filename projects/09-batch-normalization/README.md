# 09 · Batch Normalization

<div dir="rtl">

### تنفيذ Batch Normalization

**الوصف:** في هذا المشروع، ستقوم بإضافة طبقات Batch Normalization يدويًا في شبكة MLP وملاحظة كيف تساعد على تثبيت وتسريع التدريب.

**الهدف:** استخدام nn.BatchNorm1d في شبكة متعددة الطبقات (MLP) لتطبيع التفعيلات الوسيطة.

</div>

## Overview

Trains the same MLP on Fashion-MNIST with and without ``BatchNorm1d`` and compares
convergence. Shows why ``model.eval()`` matters: in eval mode BatchNorm uses its running
statistics instead of the current batch's, so single-image predictions are stable.

| | |
|---|---|
| **Dataset** | Fashion-MNIST (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/09-batch-norm/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/09-batch-normalization/main.py                 # full run with default settings
python projects/09-batch-normalization/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/09-batch-normalization/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
