# 18 · Saving and loading models

<div dir="rtl">

### حفظ وتحميل النماذج

**الوصف:** يستعرض هذا المشروع كيفية حفظ وتحميل نماذج PyTorch، سواء حفظ معلمات النموذج (state_dict) أو حفظ النموذج بالكامل. هذا ضروري لعمليات التحقق من النقاط الوسيطة (checkpointing) والنشر في الإنتاج.

**الهدف:** حفظ وإعادة تحميل نموذج مدرب باستخدام torch.save() و torch.load().

</div>

## Overview

Covers the three formats you actually need, and verifies each one reproduces the same outputs:

1. ``state_dict`` only — the recommended way to share weights;
2. a full training checkpoint (model + optimizer + epoch) to *resume* training exactly;
3. ``torch.export`` (``.pt2``) — a self-contained graph that runs without the Python class definition
   (the successor of TorchScript, which recent PyTorch releases have removed).

| | |
|---|---|
| **Dataset** | Generated in code |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/18-save-load/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/18-saving-and-loading-models/main.py                 # full run with default settings
python projects/18-saving-and-loading-models/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/18-saving-and-loading-models/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
