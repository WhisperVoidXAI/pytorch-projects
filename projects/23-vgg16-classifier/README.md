# 23 · VGG-16 image classifier on CIFAR-10

<div dir="rtl">

### VGG-16 image classifier on CIFAR-10

مشروع 23: مصنف الصور باستخدام VGG-16
**الوصف:** ينفذ هذا المشروع معمارية VGG-16، وهي شبكة عصبية التفافية عميقة تتكون من 16 طبقة. تشتهر ببساطتها واعتمادها على طبقات Conv صغيرة (3×3) متتالية.في هذا المشروع يتم استخدام نسخة مبسطة منها لتصنيف صور CIFAR-10 بسبب محدودية حجم الصور (32×32).

**الهدف:** بناء نسخة مصغرة من VGG-16 وتدريبها على مجموعة بيانات CIFAR-10.
ملاحظات تقنية
العنصر
التوضيح
Resize
تم تكبير الصور إلى 64×64 لأن VGG يحتاج خرائط خصائص أكبر
Conv Layers
جميعها تستخدم مرشح 3×3 كما في التصميم الأصلي
MaxPooling
يقلل الأبعاد تدريجيًا
Dropout
يقلل من Overfitting
Optimizer
استخدم Adam لتقارب أسرع
فكرة مهمة عن VGG
معمارية VGG تعتمد على مبدأ بسيط:
بدلاً من استخدام مرشحات كبيرة مثل 7×7 أو 11×11يتم استخدام عدة مرشحات 3×3 متتالية.
مثال:
3×3 + 3×3 + 3×3
يعادل مجال رؤية أكبر مع عدد معاملات أقل وكفاءة أعلى.

</div>

## Overview

VGG-16 built from a configuration list (13 conv layers in 5 blocks + classifier), with
BatchNorm after every convolution (VGG-16-BN) so it trains reliably from scratch. Works on
native 32×32 CIFAR-10 images (5 poolings → 1×1), which is ~16× cheaper than upscaling.

| | |
|---|---|
| **Dataset** | CIFAR-10 (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/23-vgg16/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/23-vgg16-classifier/main.py                 # full run with default settings
python projects/23-vgg16-classifier/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/23-vgg16-classifier/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
