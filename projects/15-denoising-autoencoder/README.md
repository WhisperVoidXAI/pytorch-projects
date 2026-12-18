# 15 · Image denoising with a convolutional autoencoder (MNIST)

<div dir="rtl">

### Image denoising with a convolutional autoencoder (MNIST)

مشروع 15: إزالة الضوضاء من الصور باستخدام Autoencoder
**الوصف:** يعلّم هذا المشروع نموذج Autoencoder لإزالة الضوضاء من الصور. يتعلّم النموذج إعادة بناء صور نظيفة من مدخلات مشوشة باستخدام تمثيل داخلي مضغوط.

**الهدف:** بناء Autoencoder لتنظيف صور MNIST المشوشة.
ملاحظات مهمة:
توليد الضوضاء: استخدمنا torch.randn_like(x) لإضافة ضوضاء Gaussian على كل صورة.
Clamping: لضمان أن القيم تظل بين 0 و 1 بعد إضافة الضوضاء.
Autoencoder: يتكون من Encoder لضغط الصورة و Decoder لإعادة بناء الصورة.
خسارة MSE: مناسبة لمهام إعادة البناء مثل إزالة الضوضاء.
يمكن تحسين الأداء باستخدام طبقات Conv2d بدل Linear للحصول على Autoencoder عصبي تلافيفي (CNN Autoencoder).

</div>

## Overview

Noise is added *on the fly* to each clean batch, so every noisy input is paired with its own
clean target. (The original version zipped two independently shuffled loaders, which paired
noisy images with *different* clean images, and the zip was exhausted after the first epoch.)
Reports PSNR before/after denoising and saves a noisy / denoised / clean comparison grid.

| | |
|---|---|
| **Dataset** | MNIST (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/15-denoising-autoencoder/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/15-denoising-autoencoder/main.py                 # full run with default settings
python projects/15-denoising-autoencoder/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/15-denoising-autoencoder/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show` · project-specific: `--noise`
