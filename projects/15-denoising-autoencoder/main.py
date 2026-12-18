"""15 · Image denoising with a convolutional autoencoder (MNIST).

Noise is added *on the fly* to each clean batch, so every noisy input is paired with its own
clean target. (The original version zipped two independently shuffled loaders, which paired
noisy images with *different* clean images, and the zip was exhausted after the first epoch.)
Reports PSNR before/after denoising and saves a noisy / denoised / clean comparison grid.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn
from torchvision import transforms
from torchvision.utils import save_image

from ptlab import base_parser, image_datasets, make_loaders, setup


def add_noise(x: torch.Tensor, std: float) -> torch.Tensor:
    return (x + std * torch.randn_like(x)).clamp(0.0, 1.0)


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2).item()
    return 10 * torch.log10(torch.tensor(1.0 / max(mse, 1e-10))).item()


class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.ReLU(),   # 28 → 14
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),  # 14 → 7
        )  # fmt: skip
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),  # 7 → 14
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1), nn.Sigmoid(),  # 14 → 28
        )  # fmt: skip

    def forward(self, x):
        return self.decoder(self.encoder(x))


def main(argv=None) -> dict:
    parser = base_parser(__doc__, epochs=5, batch_size=128)
    parser.add_argument("--noise", type=float, default=0.5, help="std of the Gaussian noise")
    args = parser.parse_args(argv)
    device, out = setup(args, "15-denoising-autoencoder")

    train, test, _ = image_datasets("MNIST", args.data_dir, transforms.ToTensor(), smoke=args.smoke)
    train_loader, test_loader = make_loaders(train, test, args.batch_size, args.num_workers)

    model = ConvAutoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for clean, _ in train_loader:
            clean = clean.to(device)
            loss = criterion(model(add_noise(clean, args.noise)), clean)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * clean.size(0)
        print(f"epoch {epoch}/{args.epochs} | train MSE {total / len(train_loader.dataset):.4f}")

    model.eval()
    torch.manual_seed(0)
    clean, _ = next(iter(test_loader))
    clean = clean[:8].to(device)
    noisy = add_noise(clean, args.noise)
    with torch.no_grad():
        denoised = model(noisy)
    result = {"psnr_noisy": psnr(noisy, clean), "psnr_denoised": psnr(denoised, clean)}
    print(f"PSNR noisy {result['psnr_noisy']:.1f} dB → denoised {result['psnr_denoised']:.1f} dB")
    save_image(torch.cat([noisy, denoised, clean]), out / "noisy_denoised_clean.png", nrow=8)
    return result


if __name__ == "__main__":
    main()
