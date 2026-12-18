# 27 · EfficientNet-B0 on a custom dataset

<div dir="rtl">

### EfficientNet-B0 on a custom dataset

مشروع 27: استخدام EfficientNet على مجموعة بيانات مخصصة
**الوصف:** يوضح هذا المشروع كيفية استخدام EfficientNet، وهي عائلة من الشبكات العصبية الالتفافية المصممة لتحقيق كفاءة عالية في الدقة والحسابات.يتم استخدام EfficientNet-B0 المدرب مسبقًا على ImageNet وتطبيق Transfer Learning لتصنيف مجموعة صور مخصصة.

**الهدف:** استخدام نموذج EfficientNet-B0 المدرب مسبقًا لتصنيف صور من مجموعة بيانات مخصصة عبر إعادة تدريب طبقة التصنيف النهائية.
هيكل مجموعة البيانات المطلوبة
يجب أن تكون البيانات بالشكل التالي:
custom_data/│├── train/│   ├── class1/│   │   ├── img1.jpg│   │   ├── img2.jpg│   ││   ├── class2/│       ├── img1.jpg│       ├── img2.jpg│└── test/    ├── class1/    ├── class2/
ملاحظات تقنية مهمة:
العنصر
التوضيح
EfficientNet
شبكة مصممة باستخدام Compound Scaling
Compound Scaling
موازنة العمق والعرض والدقة في النموذج
Transfer Learning
إعادة استخدام نموذج مدرب لتقليل وقت التدريب
ImageFolder
يسمح بتحميل البيانات من مجلدات مصنفة
لماذا EfficientNet مهم؟
قبل EfficientNet كانت الشبكات تكبر بطريقة عشوائية:
زيادة العمق (Depth)
أو العرض (Width)
أو حجم الصورة (Resolution)
EfficientNet قدم معادلة لتوسيع الثلاثة معًا بطريقة متوازنة.
فكرة التوسيع:
depth  ↑width  ↑resolution ↑
بمعامل مقياس واحد.
تحسين مهم للتدريب
لتسريع التدريب باستخدام GPU:
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")model.to(device)
ثم داخل التدريب:
images = images.to(device)labels = labels.to(device)

</div>

## Overview

Transfer learning on *your own* images. Organise them like this (one folder per class)::

    data/custom/train/<class_name>/*.jpg
    data/custom/test/<class_name>/*.jpg      # optional — otherwise 20% of train is used

The script builds the classifier for however many classes it finds, trains the head
(or the whole network with ``--fine-tune``), prints a per-class report and saves the model
together with its class names so it can be reused for prediction.

| | |
|---|---|
| **Dataset** | Your own images (ImageFolder) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/27-efficientnet-custom/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/27-efficientnet-custom-dataset/main.py                 # full run with default settings
python projects/27-efficientnet-custom-dataset/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/27-efficientnet-custom-dataset/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
