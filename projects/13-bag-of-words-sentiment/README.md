# 13 · Sentiment classification with Bag-of-Words

<div dir="rtl">

### Sentiment classification with Bag-of-Words

مشروع 13: تصنيف المشاعر باستخدام Bag-of-Words
**الوصف:** يبني هذا المشروع نموذج بسيط لتحليل المشاعر باستخدام Bag-of-Words (BoW) على نصوص قصيرة. يحوّل الجمل إلى متجهات ثابتة الحجم ويعلّم مصنّف للتنبؤ بمشاعر إيجابية أو سلبية.

**الهدف:** تصنيف مراجعات الأفلام إلى إيجابية أو سلبية باستخدام BoW ومتجهات تغذية أمامية (Feedforward Network).
ملاحظات:
Bag-of-Words يحول كل كلمة إلى عمود في المتجه، ويحسب عدد مرات ظهورها.
استخدام Sigmoid + BCELoss مناسب للتصنيف الثنائي.
يمكنك تحسين النموذج بإضافة طبقة مخفية أو Dropout لتجنب الإفراط في التعلّم.
عند استخدام مجموعة بيانات كبيرة، يُفضّل استخدام DataLoader لتقسيم الدُفعات (batches).

</div>

## Overview

Builds a Bag-of-Words vocabulary from scratch (unigrams + bigrams, so "not good" is its own
feature), trains a logistic-regression head in PyTorch and reports accuracy, precision,
recall and F1 on a held-out split. The corpus mixes hand-written reviews with template-generated
ones so the held-out set is large enough to be meaningful. Includes an interactive ``predict`` for new sentences.

| | |
|---|---|
| **Dataset** | Generated in code |
| **Code** | [`main.py`](main.py) |
| **Outputs** | `outputs/13-bow-sentiment/…` (figures, checkpoints) |

## Run

```bash
# from the repository root
python projects/13-bag-of-words-sentiment/main.py                 # full run with default settings
python projects/13-bag-of-words-sentiment/main.py --smoke         # 1-epoch run on tiny fake data (no download)
python projects/13-bag-of-words-sentiment/main.py --help          # every option
```

Common options: `--epochs` `--batch-size` `--lr` `--device {auto,cpu,cuda,mps}` `--seed` `--data-dir` `--output-dir` `--show`
