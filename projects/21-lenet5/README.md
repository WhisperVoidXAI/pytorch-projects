# 21 · LeNet-5 (LeCun et al., 1998) on MNIST

<div dir="rtl">

### LeNet-5 (LeCun et al., 1998) on MNIST

**الوصف:** LeNet-5 هو أحد أقدم الشبكات العصبية الالتفافية، صُمم أصلاً للتعرف على الأرقام المكتوبة يدويًا ويُعد قاعدة قوية لمهام التصنيف البسيطة للصور.

**الهدف:** تنفيذ بنية LeNet-5 وتدريبها على مجموعة بيانات MNIST.
ملاحظات:
تم استخدام F.tanh كما في النسخة الأصلية من LeNet-5، لكن يمكن استبداله بـ F.relu للحصول على أداء أسرع.
طبقات AvgPool2d تحافظ على نفس بنية LeNet-5 التقليدية.
إذا رغبت، يمكن زيادة عدد epochs لتحسين الدقة.
يمكن حفظ النموذج المدرب لاستخدامه لاحقًا:
torch.save(model.state_dict(), "lenet5_mnist.pth")

</div>

## Overview

The classic architecture: two convolution + average-pooling stages with tanh, then three
fully-connected layers. MNIST's 28×28 digits are padded to the original 32×32 input size,
so the feature-map sizes match the paper (6@28×28 → 6@14×14 → 16@10×10 → 16@5×5 → 120 → 84 → 10).

| | |
|---|---|
| **Dataset** | MNIST (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/21-lenet5/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/21-lenet5/main.py                 # full run with default settings
python projects/21-lenet5/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/21-lenet5/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
