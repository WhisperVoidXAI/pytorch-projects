# 17 · Image augmentation pipeline (CIFAR-10)

<div dir="rtl">

### Image augmentation pipeline (CIFAR-10)

مشروع 17: خط أنابيب تكبير الصور (Image Augmentation Pipeline)
**الوصف:** هذا المشروع يوضح كيفية إنشاء خط أنابيب قوي لتكبير الصور باستخدام torchvision.transforms.تساعد عمليات التكبير (Augmentation) على تحسين تعميم النموذج من خلال محاكاة تغييرات واقعية في البيانات.

**الهدف:** تطبيق سلسلة من التحويلات على صور CIFAR-10 التدريبية وعرض النتائج بصريًا.
ملاحظات مهمة:
RandomHorizontalFlip: يعكس الصور أفقياً لتقليل التحيز في الاتجاه.
RandomRotation: يدور الصور بزاوية عشوائية، ما يساعد النموذج على التعرف على الكائنات بزاويا مختلفة.
ColorJitter: يعدل السطوع، التباين، والتشبع لمحاكاة ظروف إضاءة مختلفة.
RandomResizedCrop: يضيف تنوعًا في موقع وحجم الكائن داخل الصورة.
ToTensor: يحول الصورة إلى Tensor ليتم استخدامها مباشرة في PyTorch.
يمكن توسيع خط الأنابيب بإضافة Gaussian Noise، Affine Transformations أو Cutout لزيادة التعميم أكثر.

</div>

## Overview

Builds a torchvision augmentation pipeline and visualises what each transform does to the
*same* images: the original, each augmentation on its own, and the full pipeline applied
several times. Figures are saved to ``outputs/17-augmentation``.

| | |
|---|---|
| **Dataset** | CIFAR-10 (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/17-augmentation/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/17-image-augmentation-pipeline/main.py                 # full run with default settings
python projects/17-image-augmentation-pipeline/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/17-image-augmentation-pipeline/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show` · project-specific: `--n-images`
