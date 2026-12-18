# 10 · Weight initialization

<div dir="rtl">

### Weight initialization

مشروع 10: تهيئة الأوزان (Weight Initialization)
**الوصف:** تعلم كيفية استخدام تقنيات تهيئة الأوزان المختلفة مثل Xavier و He داخل نماذج PyTorch لتحسين سرعة وتقارب التدريب.

**الهدف:** تهيئة أوزان الشبكة باستخدام دوال torch.nn.init مثل xavier_uniform_، kaiming_normal_، وغيرها.
ملاحظات:
تهيئة الأوزان مهمة:
Xavier: مناسب لشبكات مع تفعيل tanh أو sigmoid.
He (Kaiming): مناسب مع ReLU لتجنب مشكلة vanishing/exploding gradients.
الفائدة:
تسرع التقارب أثناء التدريب.
تساعد في استقرار التدرجات عبر الشبكة.

</div>

## Overview

Compares initialization schemes on a deep ReLU MLP (Fashion-MNIST): constant (all weights equal,
so neurons never become different), small random normal, Xavier/Glorot and Kaiming/He.
Prints the activation standard deviation per layer at initialization and the accuracy reached.

| | |
|---|---|
| **Dataset** | Fashion-MNIST (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/10-weight-init/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/10-weight-initialization/main.py                 # full run with default settings
python projects/10-weight-initialization/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/10-weight-initialization/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
