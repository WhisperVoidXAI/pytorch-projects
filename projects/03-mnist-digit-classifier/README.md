# 03 · MNIST digit classifier

<div dir="rtl">

### MNIST digit classifier

مشروع 3: مصنف أرقام MNIST
**الوصف:** تدريب شبكة عصبية للتعرف على الأرقام المكتوبة يدوياً (0–9) من مجموعة بيانات MNIST باستخدام PyTorch.

**الهدف:** تصنيف صور رمادية 28×28 باستخدام شبكة عصبية تغذوية (Feedforward Neural Network).

</div>

## Overview

A fully-connected network (784 → 256 → 128 → 10) that recognises handwritten digits.
Inputs are normalised with the MNIST mean/std; the best checkpoint is saved.

| | |
|---|---|
| **Dataset** | MNIST (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/03-mnist/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/03-mnist-digit-classifier/main.py                 # full run with default settings
python projects/03-mnist-digit-classifier/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/03-mnist-digit-classifier/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
