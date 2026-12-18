# 30 · Visualizing feature maps in a CNN

<div dir="rtl">

### تصور خرائط الخصائص في شبكة CNN

**الوصف:** يوضح هذا المشروع كيفية تصوير (Visualize) خرائط الخصائص (Feature Maps) من الطبقات الوسيطة في شبكة CNN. يساعد ذلك على فهم ما الذي يتعلمه النموذج والأجزاء التي يركز عليها في الصورة.

**الهدف:** استخراج وتصوير خرائط الخصائص من أول طبقة التفاف (Convolutional Layer) في شبكة CNN مدرَّبة.

</div>

## Overview

Trains a small CNN on CIFAR-10 for a few epochs (feature maps of an *untrained* network are
just noise — the original version visualised a random model), then uses forward hooks to
capture the activations of every convolution layer for one test image and plots them, along
with the learned first-layer filters.

| | |
|---|---|
| **Dataset** | CIFAR-10 (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/30-feature-maps/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/30-feature-map-visualization/main.py                 # full run with default settings
python projects/30-feature-map-visualization/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/30-feature-map-visualization/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
