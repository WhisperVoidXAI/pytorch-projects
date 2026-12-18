# 25 · Inception network (GoogLeNet) on CIFAR-10

<div dir="rtl">

### Inception network (GoogLeNet) on CIFAR-10

مشروع 25: شبكة Inception (GoogLeNet)
**الوصف:** يستخدم هذا المشروع شبكة GoogLeNet (Inception v1)، وهي شبكة التفاف عميقة تعتمد على بنية معيارية تسمى Inception Modules تسمح باستخراج خصائص متعددة المقاييس داخل الطبقة نفسها.يتم هنا تطبيق Transfer Learning باستخدام نموذج مدرب مسبقًا ثم إعادة تدريبه على بيانات CIFAR-10.

**الهدف:** إعادة تدريب الطبقة الأخيرة من نموذج GoogLeNet المدرب على ImageNet لتصنيف صور CIFAR-10.
ملاحظات تقنية:
العنصر
التوضيح
Resize
يتم تكبير صور CIFAR-10 إلى 224×224 لأن GoogLeNet مدرب على ImageNet بهذا الحجم
Transfer Learning
يتم استخدام نموذج مدرب مسبقًا لتسريع التدريب
Frozen Layers
جميع الطبقات مجمدة عدا طبقة التصنيف
Final Layer
تم تغييرها لتخرج 10 فئات بدل 1000
فكرة Inception Module
الابتكار الأساسي في GoogLeNet هو تنفيذ عدة عمليات التفاف بأحجام مختلفة في نفس الطبقة.
مثال مبسط:
1×1 Convolution3×3 Convolution5×5 Convolution3×3 Max Pooling
ثم يتم دمج (Concatenate) نتائجها.
الفائدة:
استخراج خصائص متعددة المقاييس
تقليل الحسابات باستخدام 1×1 Convolution
تحسين العمق دون زيادة التكلفة الحسابية بشكل كبير
ملاحظة عملية
يمكن تسريع التدريب باستخدام GPU:
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")model.to(device)

</div>

## Overview

Part 1 implements an Inception module from scratch (1×1, 3×3, 5×5 and pooling branches
concatenated along the channel axis) and checks its output shape.
Part 2 fine-tunes torchvision's pretrained GoogLeNet on CIFAR-10 with a new 10-class head.

| | |
|---|---|
| **Dataset** | CIFAR-10 (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/25-googlenet/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/25-googlenet-inception/main.py                 # full run with default settings
python projects/25-googlenet-inception/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/25-googlenet-inception/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
