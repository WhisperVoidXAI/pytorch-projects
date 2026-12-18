"""16 · PyTorch Lightning "hello world" on MNIST.

The same MNIST classifier as project 03, organised as a ``LightningModule`` + ``LightningDataModule``.
Lightning handles the device, the loops, logging, checkpointing and early stopping.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch import nn
from torch.nn import functional as F
from torchvision import transforms

from ptlab import base_parser, image_datasets, make_loaders, setup


class MNISTDataModule(L.LightningDataModule):
    def __init__(self, data_dir: Path, batch_size: int, smoke: bool):
        super().__init__()
        self.data_dir, self.batch_size, self.smoke = data_dir, batch_size, smoke
        self.tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

    def setup(self, stage=None):
        self.train_set, self.val_set, _ = image_datasets("MNIST", self.data_dir, self.tf, smoke=self.smoke)

    def train_dataloader(self):
        return make_loaders(self.train_set, self.val_set, self.batch_size)[0]

    def val_dataloader(self):
        return make_loaders(self.train_set, self.val_set, self.batch_size)[1]


class LitMNIST(L.LightningModule):
    def __init__(self, lr: float = 1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 10))

    def forward(self, x):
        return self.net(x)

    def _shared_step(self, batch, stage: str):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(1) == y).float().mean()
        self.log_dict({f"{stage}_loss": loss, f"{stage}_acc": acc}, prog_bar=True, on_epoch=True, on_step=False)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


def main(argv=None) -> dict:
    args = base_parser(__doc__, epochs=5).parse_args(argv)
    _, out = setup(args, "16-lightning")
    L.seed_everything(args.seed, workers=True)

    trainer = L.Trainer(
        max_epochs=args.epochs,
        accelerator="auto" if args.device == "auto" else args.device,
        default_root_dir=out,
        callbacks=[ModelCheckpoint(monitor="val_acc", mode="max"), EarlyStopping(monitor="val_loss", patience=3)],
        logger=not args.smoke,
        enable_progress_bar=not args.smoke,
        limit_train_batches=2 if args.smoke else 1.0,
        limit_val_batches=1 if args.smoke else 1.0,
    )
    model = LitMNIST(lr=args.lr)
    trainer.fit(model, datamodule=MNISTDataModule(args.data_dir, args.batch_size, args.smoke))
    metrics = {k: float(v) for k, v in trainer.callback_metrics.items()}
    print(metrics)
    return metrics


if __name__ == "__main__":
    main()
