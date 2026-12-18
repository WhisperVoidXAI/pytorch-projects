# 29 · Training with Automatic Mixed Precision (AMP)

<div dir="rtl">

### Training with Automatic Mixed Precision (AMP)

مشروع 29: التدريب باستخدام الدقة المختلطة (Mixed Precision – AMP)
الوصف
يوضح هذا المشروع كيفية استخدام التدريب بالدقة المختلطة التلقائية باستخدامtorch.cuda.amp.
تعتمد Mixed Precision على استخدام نوعين من الدقة العددية أثناء التدريب:
FP16 (Half Precision)
FP32 (Single Precision)
وذلك بهدف:
تسريع التدريب على GPU
تقليل استهلاك الذاكرة
الحفاظ على استقرار التدريب
العناصر الاساسية في AMP
المكوّن
الوظيفة
autocast()
يحدد العمليات التي يمكن تنفيذها بدقة FP16 تلقائيًا
GradScaler
يمنع مشاكل underflow في التدرجات
scaler.scale()
يضخم قيمة الخسارة قبل الحساب العكسي
scaler.step()
تحديث الأوزان بشكل آمن
scaler.update()
تحديث معامل القياس تلقائيًا
لماذا Mixed Precision مهم؟
بدون AMP:
جميع العمليات تتم بدقة FP32
استهلاك ذاكرة أكبر
تدريب أبطأ
مع AMP:
بعض العمليات تتم بدقة FP16
زيادة سرعة التدريب
تقليل استهلاك VRAM
نفس الدقة تقريبًا
مقارنة تقريبية
النوع
استهلاك الذاكرة
السرعة
FP32
مرتفع
عادي
Mixed Precision
أقل بكثير
أسرع
ملاحظة مهمة
AMP يعمل فقط عند وجود GPU.إذا كان الجهاز يعمل على CPU فلن يظهر فرق كبير في الأداء.

</div>

## Overview

Trains the same CNN in FP32 and with AMP (``torch.autocast`` + ``torch.amp.GradScaler``, the
current API — ``torch.cuda.amp`` is deprecated) and compares speed, peak GPU memory and accuracy.
On a CPU-only machine AMP is skipped gracefully (the original crashed or silently did nothing).

| | |
|---|---|
| **Dataset** | CIFAR-10 (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/29-amp/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/29-mixed-precision-training/main.py                 # full run with default settings
python projects/29-mixed-precision-training/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/29-mixed-precision-training/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
