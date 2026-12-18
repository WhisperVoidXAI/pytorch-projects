# 20 · Manual batching vs DataLoader

<div dir="rtl">

### مقارنة بين حلقة التدريب اليدوية و DataLoader

**الوصف:** يقارن هذا المشروع بين التجزئة اليدوية للبيانات (manual batching) واستخدام فئة DataLoader المدمجة في PyTorch للتكرار على مجموعات البيانات. يوضح هذا سبب تفضيل DataLoader في معظم خطوط أنابيب التدريب.

**الهدف:** مقارنة حلقة تدريب يدوية مع حلقة تستخدم DataLoader للتجزئة (batching).

</div>

## Overview

Trains the same model for the same number of epochs in two ways and compares time and accuracy:

* manual slicing of pre-loaded tensors (fast, but no shuffling or transforms unless you add them),
* ``torch.utils.data.DataLoader`` (shuffling, transforms, parallel workers, pinned memory).

The manual version here also shuffles each epoch — without it the model sees batches in the
same order every epoch, which usually hurts generalisation.

| | |
|---|---|
| **Dataset** | MNIST (auto-download) |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/20-batching/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/20-manual-batching-vs-dataloader/main.py                 # full run with default settings
python projects/20-manual-batching-vs-dataloader/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/20-manual-batching-vs-dataloader/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
