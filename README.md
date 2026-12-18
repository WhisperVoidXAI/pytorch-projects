# PyTorch Projects — 30 Hands-On Deep Learning Projects

[![CI](https://github.com/WhisperVoidXAI/pytorch-projects/actions/workflows/ci.yml/badge.svg)](https://github.com/WhisperVoidXAI/pytorch-projects/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

A structured path through deep learning with PyTorch — from fitting a straight line with raw autograd
to fine-tuning EfficientNet on your own images, quantising MobileNetV2 for mobile and training with
mixed precision. Every project is a single, readable `main.py` that runs end to end, saves its figures
and checkpoints, and is smoke-tested in CI.

<div dir="rtl">

**بالعربية:** ٣٠ مشروعاً عملياً في PyTorch مرتبة من الأساسيات إلى المعماريات الشهيرة والتعلم بالنقل والنشر.
كل مشروع ملف `main.py` واحد واضح يعمل من البداية للنهاية، مع ملف README بالعربية والإنجليزية يشرح الفكرة والهدف وطريقة التشغيل.
جميع المشاريع تعمل على CPU أو GPU (CUDA) أو Apple Silicon (MPS) تلقائياً، وتُختبر كلها آلياً في كل تحديث.

</div>

## Projects

### 🧱 Foundations

Tensors, autograd and the core training loop

| # | Project | المشروع | Data |
|---|---|---|---|
| 01 | [Linear regression from scratch](projects/01-linear-regression-from-scratch) | الانحدار الخطي من الصفر (Linear Regression from Scratch) | Generated in code |
| 02 | [Logistic regression classifier](projects/02-logistic-regression) | Logistic regression classifier | Generated in code |
| 05 | [Neural network with a custom activation (Swish)](projects/05-custom-activation-swish) | Neural network with a custom activation (Swish) | Generated in code |
| 08 | [Monitoring gradients with backward hooks](projects/08-gradient-hooks) | Monitoring gradients with backward hooks | Generated in code |
| 10 | [Weight initialization](projects/10-weight-initialization) | Weight initialization | Fashion-MNIST |
| 12 | [XOR neural network](projects/12-xor-neural-network) | شبكة XOR العصبية | Generated in code |
| 18 | [Saving and loading models](projects/18-saving-and-loading-models) | حفظ وتحميل النماذج | Generated in code |
| 20 | [Manual batching vs DataLoader](projects/20-manual-batching-vs-dataloader) | مقارنة بين حلقة التدريب اليدوية و DataLoader | MNIST |

### 🛠️ Training techniques

Regularisation, normalisation, augmentation, evaluation and speed

| # | Project | المشروع | Data |
|---|---|---|---|
| 07 | [Multi-layer perceptron with Dropout](projects/07-mlp-with-dropout) | Multi-layer perceptron with Dropout | Fashion-MNIST |
| 09 | [Batch Normalization](projects/09-batch-normalization) | تنفيذ Batch Normalization | Fashion-MNIST |
| 16 | [PyTorch Lightning "hello world" on MNIST](projects/16-pytorch-lightning-mnist) | PyTorch Lightning Hello World | MNIST |
| 17 | [Image augmentation pipeline (CIFAR-10)](projects/17-image-augmentation-pipeline) | Image augmentation pipeline (CIFAR-10) | CIFAR-10 |
| 19 | [Confusion matrix visualization (Fashion-MNIST)](projects/19-confusion-matrix) | Confusion matrix visualization (Fashion-MNIST) | Fashion-MNIST |
| 29 | [Training with Automatic Mixed Precision (AMP)](projects/29-mixed-precision-training) | Training with Automatic Mixed Precision (AMP) | CIFAR-10 |
| 30 | [Visualizing feature maps in a CNN](projects/30-feature-map-visualization) | تصور خرائط الخصائص في شبكة CNN | CIFAR-10 |

### 🖼️ Image classification

End-to-end classifiers on standard datasets

| # | Project | المشروع | Data |
|---|---|---|---|
| 03 | [MNIST digit classifier](projects/03-mnist-digit-classifier) | MNIST digit classifier | MNIST |
| 04 | [Binary image classifier (cats vs dogs)](projects/04-cats-vs-dogs-classifier) | مصنف ثنائي للصور (قطط مقابل كلاب) | Your own images (ImageFolder) |
| 06 | [Softmax classifier on Fashion-MNIST](projects/06-softmax-classifier-fashion-mnist) | مصنف Softmax على FashionMNIST | Fashion-MNIST |
| 11 | [Handwritten character recognition (EMNIST Balanced, 47 classes)](projects/11-emnist-handwritten-characters) | Handwritten character recognition (EMNIST Balanced, 47 classes) | EMNIST Balanced |
| 14 | [CNN on CIFAR-10](projects/14-cnn-cifar10) | شبكة CNN على CIFAR-10 | CIFAR-10 |

### 🏛️ Classic CNN architectures

Landmark networks implemented from the papers

| # | Project | المشروع | Data |
|---|---|---|---|
| 21 | [LeNet-5 (LeCun et al., 1998) on MNIST](projects/21-lenet5) | LeNet-5 (LeCun et al., 1998) on MNIST | MNIST |
| 22 | [AlexNet from scratch (Krizhevsky et al., 2012) on CIFAR-10](projects/22-alexnet-from-scratch) | إعادة إنشاء AlexNet من الصفر | CIFAR-10 |
| 23 | [VGG-16 image classifier on CIFAR-10](projects/23-vgg16-classifier) | VGG-16 image classifier on CIFAR-10 | CIFAR-10 |
| 25 | [Inception network (GoogLeNet) on CIFAR-10](projects/25-googlenet-inception) | Inception network (GoogLeNet) on CIFAR-10 | CIFAR-10 |
| 28 | [Custom CNN with skip connections (residual blocks) on CIFAR-10](projects/28-cnn-skip-connections) | شبكة CNN مخصّصة مع وصلات تخطي (Skip Connections) | CIFAR-10 |

### 🚀 Transfer learning & deployment

Pretrained backbones, custom datasets, export and quantisation

| # | Project | المشروع | Data |
|---|---|---|---|
| 24 | [ResNet-18 transfer learning on CIFAR-10](projects/24-resnet18-transfer-learning) | ResNet-18 باستخدام Transfer Learning | CIFAR-10 |
| 26 | [MobileNetV2 for mobile inference](projects/26-mobilenetv2-mobile-inference) | MobileNetV2 للاستدلال على الأجهزة المحمولة | CIFAR-10 |
| 27 | [EfficientNet-B0 on a custom dataset](projects/27-efficientnet-custom-dataset) | EfficientNet-B0 on a custom dataset | Your own images (ImageFolder) |

### 🔤 NLP & unsupervised learning

| # | Project | المشروع | Data |
|---|---|---|---|
| 13 | [Sentiment classification with Bag-of-Words](projects/13-bag-of-words-sentiment) | Sentiment classification with Bag-of-Words | Generated in code |
| 15 | [Image denoising with a convolutional autoencoder (MNIST)](projects/15-denoising-autoencoder) | Image denoising with a convolutional autoencoder (MNIST) | MNIST |

## Quick start

```bash
git clone https://github.com/WhisperVoidXAI/pytorch-projects.git
cd pytorch-projects
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # for a GPU build see pytorch.org/get-started

python projects/14-cnn-cifar10/main.py                # train a CIFAR-10 CNN
python projects/14-cnn-cifar10/main.py --epochs 5 --batch-size 256 --device cuda
python projects/14-cnn-cifar10/main.py --smoke        # 1-epoch check on fake data, no download
```

Datasets download automatically into `data/`; figures and checkpoints are written to `outputs/<project>/`.

Every project accepts the same core options:

| Option | Meaning |
|---|---|
| `--epochs`, `--batch-size`, `--lr` | training hyper-parameters (each project has sensible defaults) |
| `--device auto\|cpu\|cuda\|mps` | `auto` picks CUDA → Apple MPS → CPU |
| `--seed` | reproducible runs |
| `--data-dir`, `--output-dir` | where datasets and results go |
| `--smoke` | tiny run on synthetic data — verifies the code without downloading anything |
| `--show` | also open figures in a window |

## Repository layout

```
pytorch-projects/
├── ptlab/                  # shared toolkit used by all projects
│   ├── cli.py              #   common command-line options + setup (seed, device, output dir)
│   ├── data.py             #   dataset factory (MNIST, Fashion-MNIST, EMNIST, CIFAR-10) + loaders
│   ├── training.py         #   fit / evaluate / predict loops, AMP, checkpoints, History plots
│   ├── metrics.py          #   confusion matrix, precision / recall / F1 report
│   ├── transfer.py         #   transfer-learning helpers (ImageNet transforms, freezing)
│   └── utils.py            #   device selection, seeding, parameter counts
├── projects/NN-name/       # one folder per project: main.py + README.md
├── tests/                  # unit tests + a smoke test that runs all 30 projects
└── .github/workflows/      # CI: ruff + pytest on Python 3.11 and 3.12
```

## Engineering notes

* **Correct evaluation everywhere** — `model.eval()` + `torch.no_grad()` for every test pass, so Dropout and
  BatchNorm behave properly.
* **Modern PyTorch APIs** — `weights=` enums instead of the deprecated `pretrained=True`, `torch.amp`
  instead of `torch.cuda.amp`, `register_full_backward_hook`, `torch.export` instead of TorchScript.
* **Device-agnostic** — every project runs unchanged on CPU, CUDA or Apple Silicon.
* **Reproducible** — seeded runs, best-checkpoint saving and training curves for every model.
* **Tested** — `pytest` runs each project for one epoch on synthetic data, and CI runs it on every push.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q          # ~1 minute on a laptop CPU
```

## License

[MIT](LICENSE) © WhisperVoidXAI
