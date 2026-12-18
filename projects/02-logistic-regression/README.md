# 02 · Logistic regression classifier

<div dir="rtl">

### Logistic regression classifier

مشروع 2: مصنف الانحدار اللوجستي (Logistic Regression Classifier)
الوصف
هذا المشروع يبني مصنف ثنائي (Binary Classifier) باستخدام الانحدار اللوجستي في PyTorch.

**الهدف:** تصنيف نقاط في فضاء ثنائي الأبعاد (2D) إلى فئتين (0 أو 1).
الدالة المستخدمة: Sigmoid مع Binary Cross-Entropy Loss.
المعادلة الأساسية للنموذج:
y=σ(wx+b)y = \sigma(wx + b)y=σ(wx+b)
حيث:
www هو الوزن (weight)
bbb هو الانحياز (bias)
σ\sigmaσ هي دالة سيجمويد (Sigmoid)

</div>

## Overview

Binary classification of two overlapping 2-D Gaussian clusters with a single linear layer.
Uses ``BCEWithLogitsLoss`` (numerically stabler than Sigmoid + BCELoss), a train/test split,
and plots the learned decision boundary.

| | |
|---|---|
| **Dataset** | Generated in code |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/02-logistic-regression/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/02-logistic-regression/main.py                 # full run with default settings
python projects/02-logistic-regression/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/02-logistic-regression/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
