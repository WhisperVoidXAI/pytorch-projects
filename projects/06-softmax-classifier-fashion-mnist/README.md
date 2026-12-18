# 06 · Softmax classifier on Fashion-MNIST

<div dir="rtl">

### مصنف Softmax على FashionMNIST

**الوصف:** في هذا المشروع، ستقوم ببناء مصنف شبكة عصبية باستخدام طبقة إخراج Softmax لتصنيف عناصر الملابس من مجموعة بيانات FashionMNIST.يعد هذا مقدمة ممتازة لتصنيف متعدد الفئات باستخدام Softmax وخسارة Cross-Entropy.

**الهدف:** تدريب نموذج لتصنيف الصور إلى 10 فئات ملابس باستخدام طبقة Softmax.

</div>

## Overview

Multinomial logistic regression: a single linear layer from 784 pixels to 10 logits.
``CrossEntropyLoss`` applies log-softmax internally; softmax is applied explicitly only to
show class probabilities for a few test images.

| | |
|---|---|
| **Dataset** | Fashion-MNIST (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/06-softmax-fashion-mnist/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/06-softmax-classifier-fashion-mnist/main.py                 # full run with default settings
python projects/06-softmax-classifier-fashion-mnist/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/06-softmax-classifier-fashion-mnist/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
