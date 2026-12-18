# 19 · Confusion matrix visualization (Fashion-MNIST)

<div dir="rtl">

### Confusion matrix visualization (Fashion-MNIST)

مشروع 19: عرض مصفوفة الالتباس (Confusion Matrix Visualization)
**الوصف:** يوضح المشروع كيفية حساب وعرض مصفوفة الالتباس (Confusion Matrix) لنموذج تصنيف باستخدام sklearn.metrics و matplotlib.

**الهدف:** تقييم أداء النموذج عن طريق عرض دقة التنبؤ لكل فئة بشكل مرئي.
ملاحظات مهمة:
ConfusionMatrixDisplay يعرض بوضوح أخطاء النموذج لكل فئة.
all_preds و all_labels تجمع التنبؤات والملصقات الحقيقية لكل البيانات.
يمكن تعديل cmap لتغيير ألوان المصفوفة حسب الرغبة ('Reds', 'Greens', 'Blues').
لتقييم نموذج مدرب فعليًا، استبدل النموذج الافتراضي بتحميل الأوزان المدربة:
model.load_state_dict(torch.load("trained_fashion_model.pth"))

</div>

## Overview

Trains a classifier first — the original version built the confusion matrix from an
*untrained* model, so it showed random predictions — then plots a normalised confusion matrix,
prints per-class precision/recall/F1 and lists the most frequently confused class pairs.

| | |
|---|---|
| **Dataset** | Fashion-MNIST (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/19-confusion-matrix/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/19-confusion-matrix/main.py                 # full run with default settings
python projects/19-confusion-matrix/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/19-confusion-matrix/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
