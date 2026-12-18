# 07 · Multi-layer perceptron with Dropout

<div dir="rtl">

### Multi-layer perceptron with Dropout

مشروع 7: Multi-layer Perceptron مع Dropout
**الوصف:** بناء شبكة عصبية متعددة الطبقات (MLP) مع استخدام طبقات Dropout لمنع الإفراط في التعلّم على مجموعة بيانات FashionMNIST.

**الهدف:** تصنيف صور FashionMNIST باستخدام MLP مع Dropout بين الطبقات لتحسين القدرة على التعميم.
ملاحظات:
Dropout:
تُستخدم لمنع الشبكة من الإفراط في التعلّم عن طريق تعطيل بعض الوحدات عشوائيًا خلال التدريب.
هنا النسبة 0.5 أي 50% من الوحدات سيتم تعطيلها أثناء كل تمرير تدريبي.
MLP متعدد الطبقات:
الطبقة الأولى: 256 خلية عصبية، الطبقة الثانية: 128 خلية عصبية.
ReLU بين الطبقات لإدخال اللاخطية.
CrossEntropyLoss: مناسب لتصنيف متعدد الفئات بدون تحويل المخرجات لـ Softmax (لأن الخسارة تقوم بذلك داخليًا).
Adam Optimizer: يحسن سرعة التعلّم مقارنة بـ SGD.

</div>

## Overview

Trains the same MLP on Fashion-MNIST with and without Dropout and compares the gap between
training and test accuracy (overfitting). Evaluation runs in ``model.eval()`` mode so Dropout
is switched off — forgetting this is a classic bug that lowers test accuracy.

| | |
|---|---|
| **Dataset** | Fashion-MNIST (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/07-mlp-dropout/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/07-mlp-with-dropout/main.py                 # full run with default settings
python projects/07-mlp-with-dropout/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/07-mlp-with-dropout/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show` · project-specific: `--dropout`
