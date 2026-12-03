"""LightningModule for the image VAE of `robust_gcf.models.autoencoder` (the torch-vae recipe).

Loss per image, averaged over the batch:

    sum_pixels (x_rec - x)^2 + kl_weight * KL(q(z|x) || N(0, I))

torch-vae sums both terms over the batch with kl_weight = 1 and AdamW (lr 3e-4); averaging over
the batch only rescales the gradient, which Adam(W) does not care about.

Lightning is the training harness only: the artifact is the model in `lit.ae`, saved with
`models.autoencoder.save_autoencoder`.

Logged: train/{loss, mse, kl}, val/{loss, mse, psnr, kl} (mse per pixel, kl per image).
Reconstructions of the first validation batch are written to `sample_dir` each epoch
(top row input, bottom row output).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

try:
    import lightning.pytorch as pl
except ImportError:  # pragma: no cover
    import pytorch_lightning as pl

from robust_gcf.models.autoencoder import Autoencoder


class LitAutoencoder(pl.LightningModule):
    def __init__(self, ae: Autoencoder, lr: float = 3e-4, weight_decay: float = 0.01, kl_weight: float = 1.0,
                 sample_dir: Optional[str] = None, n_samples: int = 16):
        super().__init__()
        self.ae = ae
        self.save_hyperparameters(ignore=["ae"])
        self._val_samples = None

    def _step(self, x: torch.Tensor, sample_posterior: bool):
        """(loss, x_rec, squared error per image, kl per image)."""
        x_rec, kl = self.ae(x, sample_posterior=sample_posterior)
        squared_error = (x_rec - x).pow(2).flatten(1).sum(1)
        return (squared_error + self.hparams.kl_weight * kl).mean(), x_rec, squared_error, kl

    def training_step(self, batch, batch_idx):
        x = batch["image"]
        loss, _, squared_error, kl = self._step(x, sample_posterior=True)
        self.log("train/loss", loss, prog_bar=True, batch_size=len(x))
        self.log_dict({"train/mse": squared_error.mean().detach() / x[0].numel(),
                       "train/kl": kl.mean().detach()}, batch_size=len(x))
        return loss

    def validation_step(self, batch, batch_idx):
        x = batch["image"]
        loss, x_rec, squared_error, kl = self._step(x, sample_posterior=False)
        mse = squared_error / x[0].numel()
        psnr = (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).mean()
        self.log_dict({"val/loss": loss, "val/mse": mse.mean(), "val/psnr": psnr, "val/kl": kl.mean()},
                      batch_size=len(x))
        if batch_idx == 0 and self.hparams.sample_dir:
            n = self.hparams.n_samples
            self._val_samples = torch.cat([x[:n], x_rec[:n]]).float().cpu()

    def on_validation_epoch_end(self):
        if self._val_samples is None or self.trainer.sanity_checking:
            return
        from torchvision.utils import save_image

        folder = Path(self.hparams.sample_dir)
        folder.mkdir(parents=True, exist_ok=True)
        save_image(self._val_samples, folder / f"epoch{self.current_epoch:03d}.png",
                   nrow=len(self._val_samples) // 2)
        self._val_samples = None

    def configure_optimizers(self):
        return torch.optim.AdamW(self.ae.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
