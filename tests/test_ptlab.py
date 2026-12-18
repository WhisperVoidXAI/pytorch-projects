import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ptlab import History, evaluate, fit, get_device, set_seed
from ptlab.training import _accuracy


def test_accuracy_multiclass_and_binary():
    assert _accuracy(torch.tensor([[2.0, 1.0], [0.0, 3.0]]), torch.tensor([0, 1])) == 2
    assert _accuracy(torch.tensor([[1.5], [-2.0]]), torch.tensor([1, 1])) == 1


def test_fit_learns_separable_problem(tmp_path):
    set_seed(0)
    x = torch.randn(400, 2)
    y = (x[:, 0] + x[:, 1] > 0).long()
    loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)
    model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))
    h = fit(
        model,
        loader,
        loader,
        nn.CrossEntropyLoss(),
        torch.optim.Adam(model.parameters(), 0.01),
        torch.device("cpu"),
        epochs=15,
        checkpoint=tmp_path / "best.pt",
    )
    assert h.best_val_acc > 0.95
    assert (tmp_path / "best.pt").exists()
    assert isinstance(h, History) and len(h.train_loss) == 15
    h.plot(tmp_path / "h.png")


def test_evaluate_uses_eval_mode():
    model = nn.Sequential(nn.Linear(2, 2), nn.Dropout(0.99))
    loader = DataLoader(TensorDataset(torch.randn(8, 2), torch.zeros(8, dtype=torch.long)), batch_size=4)
    evaluate(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"))
    assert not model.training


def test_device():
    assert get_device("cpu").type == "cpu"
    assert get_device().type in {"cpu", "cuda", "mps"}


def test_confusion_matrix_and_report():
    from ptlab.metrics import classification_report, confusion_matrix

    cm = confusion_matrix([0, 1, 1, 2, 2, 2], [0, 1, 2, 2, 2, 1], 3)
    assert cm.tolist() == [[1, 0, 0], [0, 1, 1], [0, 1, 2]]
    text, report = classification_report(cm, ["a", "b", "c"])
    assert abs(report["accuracy"] - 4 / 6) < 1e-9
    assert report["a"]["f1"] == 1.0 and report["c"]["support"] == 3
    assert "macro avg" in text
