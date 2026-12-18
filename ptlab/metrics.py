"""Classification metrics in pure PyTorch: confusion matrix, per-class report and plotting."""

from __future__ import annotations

from pathlib import Path

import torch


def confusion_matrix(preds, labels, n_classes: int) -> torch.Tensor:
    """cm[i, j] = number of samples of true class i predicted as class j."""
    preds, labels = torch.as_tensor(preds).long(), torch.as_tensor(labels).long()
    idx = labels * n_classes + preds
    return torch.bincount(idx, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def classification_report(cm: torch.Tensor, class_names: list[str]) -> tuple[str, dict]:
    """Per-class precision / recall / F1 / support plus accuracy and macro averages."""
    cm = cm.double()
    tp = cm.diag()
    support = cm.sum(1)
    precision = torch.where(cm.sum(0) > 0, tp / cm.sum(0).clamp(min=1), torch.zeros_like(tp))
    recall = torch.where(support > 0, tp / support.clamp(min=1), torch.zeros_like(tp))
    f1 = torch.where(precision + recall > 0, 2 * precision * recall / (precision + recall).clamp(min=1e-12),
                     torch.zeros_like(tp))  # fmt: skip

    report = {
        name: {"precision": p.item(), "recall": r.item(), "f1": f.item(), "support": int(s.item())}
        for name, p, r, f, s in zip(class_names, precision, recall, f1, support, strict=True)
    }
    report["accuracy"] = (tp.sum() / cm.sum().clamp(min=1)).item()
    report["macro avg"] = {"precision": precision.mean().item(), "recall": recall.mean().item(),
                           "f1": f1.mean().item(), "support": int(support.sum().item())}  # fmt: skip

    width = max(12, *(len(n) for n in class_names))
    lines = [f"{'':>{width}}  precision  recall  f1-score  support"]
    for name in [*class_names, "macro avg"]:
        m = report[name]
        lines.append(f"{name:>{width}}  {m['precision']:9.3f}  {m['recall']:6.3f}  {m['f1']:8.3f}  {m['support']:7d}")
    lines.append(f"{'accuracy':>{width}}  {report['accuracy']:9.3f}")
    return "\n".join(lines), report


def plot_confusion_matrix(cm: torch.Tensor, class_names: list[str], path: Path, *, normalize: bool = True,
                          title: str = "Confusion matrix", show: bool = False) -> None:  # fmt: skip
    import matplotlib.pyplot as plt

    data = cm.double()
    if normalize:
        data = data / data.sum(1, keepdim=True).clamp(min=1)
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(1 + 0.8 * n, 0.8 + 0.7 * n))
    im = ax.imshow(data, cmap="Blues", vmin=0)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set(xticks=range(n), yticks=range(n), xlabel="predicted", ylabel="true", title=title)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    threshold = data.max().item() / 2
    for i in range(n):
        for j in range(n):
            value = data[i, j].item()
            ax.text(j, i, f"{value:.2f}" if normalize else int(value), ha="center", va="center", fontsize=8,
                    color="white" if value > threshold else "black")  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    if show:
        plt.show()
    plt.close(fig)
