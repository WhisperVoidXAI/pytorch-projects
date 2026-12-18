# 28 · Custom CNN with skip connections (residual blocks) on CIFAR-10

<div dir="rtl">

### شبكة CNN مخصّصة مع وصلات تخطي (Skip Connections)

**الوصف:** يقوم هذا المشروع ببناء بنية شبكة عصبية التفافية CNN مخصّصة تتضمن وصلات تخطي (Skip Connections)، وهو مفهوم اشتهرت به شبكة ResNet. تساعد وصلات التخطي في تقليل مشكلة تلاشي التدرجات (Vanishing Gradients) وتمكّن من بناء شبكات أعمق.

**الهدف:** تصميم شبكة CNN تحتوي على وصلات تخطي وتدريبها على مجموعة بيانات CIFAR-10 لتصنيف الصور.

</div>

## Overview

Implements a ResNet-style ``ResidualBlock`` — output = ReLU(F(x) + shortcut(x)) — including
a 1×1 projection shortcut when the number of channels or the resolution changes, and compares
a deep plain CNN against the same depth with skip connections.

| | |
|---|---|
| **Dataset** | CIFAR-10 (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/28-skip-connections/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/28-cnn-skip-connections/main.py                 # full run with default settings
python projects/28-cnn-skip-connections/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/28-cnn-skip-connections/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
