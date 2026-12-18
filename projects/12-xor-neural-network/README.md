# 12 · XOR neural network

<div dir="rtl">

### شبكة XOR العصبية

**الوصف:** يعرض هذا المشروع كيفية حل مشكلة XOR الكلاسيكية باستخدام شبكة عصبية صغيرة. يُظهر كيف يمكن للنماذج غير الخطية تعلم العلاقات التي لا تستطيع النماذج الخطية تعلمها.

**الهدف:** تدريب شبكة عصبية لتعلم جدول الحقيقة الخاص بعملية XOR.

</div>

## Overview

XOR is not linearly separable, so a single layer cannot learn it. This project proves that:
a linear model gets stuck at 50–75% accuracy, while one hidden layer solves it perfectly.
It also plots the non-linear decision surface the network learns.

| | |
|---|---|
| **Dataset** | Generated in code |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/12-xor/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/12-xor-neural-network/main.py                 # full run with default settings
python projects/12-xor-neural-network/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/12-xor-neural-network/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
