# 04 · Binary image classifier (cats vs dogs)

<div dir="rtl">

### مصنف ثنائي للصور (قطط مقابل كلاب)

**الوصف:** تدريب مصنف ثنائي لتمييز صور القطط عن الكلاب باستخدام شبكة عصبية التفافية (CNN).هذا المشروع يقدم مفاهيم مجلدات الصور، التصنيف الثنائي، وبنية الشبكة العصبية الالتفافية.

**الهدف:** تصنيف الصور المدخلة على أنها إما قط أو كلب باستخدام شبكة CNN.

</div>

## Overview

A small CNN trained on an ``ImageFolder`` dataset. Put images in::

    data/cats_vs_dogs/train/cat/*.jpg   data/cats_vs_dogs/train/dog/*.jpg
    data/cats_vs_dogs/val/cat/*.jpg     data/cats_vs_dogs/val/dog/*.jpg

(If there is no ``val`` folder, 20% of ``train`` is held out.) The model outputs one logit and
is trained with ``BCEWithLogitsLoss``; training uses flip/rotation augmentation.

| | |
|---|---|
| **Dataset** | Your own images (ImageFolder) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/04-cats-vs-dogs/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/04-cats-vs-dogs-classifier/main.py                 # full run with default settings
python projects/04-cats-vs-dogs-classifier/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/04-cats-vs-dogs-classifier/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
