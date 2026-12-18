# 05 · Neural network with a custom activation (Swish)

<div dir="rtl">

### Neural network with a custom activation (Swish)

مشروع 5: شبكة عصبية مع دالة تفعيل مخصصة (Swish)
**الوصف:** تنفيذ شبكة عصبية تستخدم دالة تفعيل مخصصة بدلاً من الدوال المدمجة مثل ReLU أو Sigmoid.

**الهدف:** استخدام دالة تفعيل مخصصة داخل شبكة عصبية تغذوية (Feedforward Neural Network) لتقريب دالة موجية ضوضائية.

</div>

## Overview

Implements Swish, f(x) = x · sigmoid(βx), as an ``nn.Module`` with an optional learnable β,
checks it against PyTorch's built-in SiLU, and compares Swish vs ReLU on fitting a noisy sine wave.

| | |
|---|---|
| **Dataset** | Generated in code |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/05-swish/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/05-custom-activation-swish/main.py                 # full run with default settings
python projects/05-custom-activation-swish/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/05-custom-activation-swish/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
