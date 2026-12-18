# 08 · Monitoring gradients with backward hooks

<div dir="rtl">

### Monitoring gradients with backward hooks

مشروع 8: مراقبة التدرجات باستخدام Backward Hooks
**الوصف:** استخدام الـ hooks في PyTorch لمراقبة التدرجات (gradients) التي تمر عبر طبقات الشبكة أثناء التدريب. هذه الطريقة مفيدة لفهم سلوك الشبكة، التصحيح، وتفسير النتائج.

**الهدف:** التقاط وطباعة التدرجات لطبقات وسيطة في الشبكة العصبية باستخدام backward hooks.
ملاحظات:
Backwards Hooks:
grad_input: التدرجات الداخلة للطبقة (بالنسبة للمدخلات والأوزان).
grad_output: التدرجات الخارجة من الطبقة (المخرجات).
يمكن استخدامها لتصحيح الأخطاء أو فهم سلوك الشبكة.
أين نضع الـ hook؟
هنا تم وضعه على fc1، ويمكن تكراره لأي طبقة أخرى.
أهمية:
يسمح بالتحقق من انحدار التدرجات (gradient flow)، وهو أمر أساسي لتجنب مشاكل مثل vanishing أو exploding gradients.

</div>

## Overview

Registers ``register_full_backward_hook`` on every Linear layer (the old ``register_backward_hook``
is deprecated and can report wrong gradients) plus tensor hooks on the weights, records the
gradient norm of each layer at every step, and plots how gradients flow through a deep MLP —
with Sigmoid (vanishing gradients) versus ReLU.

| | |
|---|---|
| **Dataset** | Generated in code |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/08-gradient-hooks/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/08-gradient-hooks/main.py                 # full run with default settings
python projects/08-gradient-hooks/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/08-gradient-hooks/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
