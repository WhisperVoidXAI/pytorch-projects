# 11 · Handwritten character recognition (EMNIST Balanced, 47 classes)

<div dir="rtl">

### Handwritten character recognition (EMNIST Balanced, 47 classes)

مشروع 11: التعرف على الحروف اليدوية (EMNIST)
**الوصف:** يستخدم هذا المشروع مجموعة بيانات EMNIST (نسخة موسعة من MNIST تحتوي على أرقام وحروف) لتدريب نموذج CNN للتعرف على الحروف والأرقام المكتوبة يدويًا.

**الهدف:** تصنيف الحروف والأرقام اليدوية من مجموعة EMNIST Balanced (47 فئة) باستخدام شبكة عصبية التلافيفية (CNN).
ملاحظات:
EMNIST Balanced يحتوي على 47 فئة (10 أرقام + 26 حرف + بعض الأحرف الكبيرة).
تدوير الصور ضروري لأن بعض صور EMNIST تكون مائلة مقارنة بـ MNIST.
يمكنك تحسين الأداء بإضافة Dropout أو BatchNorm بين الطبقات التلافيفية والطبقات المخفية.
استخدام Adam optimizer يساعد في تسريع التقارب مقارنة بـ SGD التقليدي.

</div>

## Overview

A CNN with BatchNorm and Dropout for digits and letters. EMNIST images are stored transposed,
so each image is flipped and rotated back to upright (the original version only rotated, which
left the characters mirrored). Light augmentation helps with handwriting variation.

| | |
|---|---|
| **Dataset** | EMNIST Balanced (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/11-emnist/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/11-emnist-handwritten-characters/main.py                 # full run with default settings
python projects/11-emnist-handwritten-characters/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/11-emnist-handwritten-characters/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
