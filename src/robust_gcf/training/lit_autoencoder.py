"""LightningModule for the image VAE of `robust_gcf.models.autoencoder`.

Loss (the LDM / taming recipe, written per pixel so the weights do not depend on resolution):

    nll  = mean |x - x_rec| + perceptual_weight * LPIPS(x, x_rec)
    loss = nll + kl_weight * KL / (C * H * W)             (= LDM's kl_weight, e.g. 1e-6)
    + after `disc_start` autoencoder steps: adaptive_weight * disc_weight * (-D(x_rec)),
      with a PatchGAN D trained on the hinge loss. disc_weight = 0 disables the GAN.

LPIPS and the GAN are what make reconstructions sharp; L1 alone gives blur.

Lightning is the training harness only: the artifact is the diffusers model in `lit.ae`,
saved with `models.autoencoder.save_autoencoder`.

Logged: train/{l1, lpips, kl, nll, g_loss, d_weight, d_loss, logits_real, logits_fake}
        val/{l1, mse, psnr, lpips, kl, nll} each epoch. Reconstructions of the first
        validation batch are written to `sample_dir` (top row input, bottom row output).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

try:
    import lightning.pytorch as pl
except ImportError:  # pragma: no cover
    import pytorch_lightning as pl

from robust_gcf.models.autoencoder import Autoencoder


class PatchDiscriminator(nn.Module):
    """PatchGAN discriminator (pix2pix / taming `NLayerDiscriminator`), input in [-1, 1]."""

    def __init__(self, in_channels: int, ndf: int = 64, n_layers: int = 3):
        super().__init__()
        layers = [nn.Conv2d(in_channels, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers + 1):
            prev, mult = mult, min(2 ** n, 8)
            stride = 2 if n < n_layers else 1
            layers += [nn.Conv2d(ndf * prev, ndf * mult, 4, stride, 1, bias=False),
                       nn.BatchNorm2d(ndf * mult), nn.LeakyReLU(0.2, True)]
        layers.append(nn.Conv2d(ndf * mult, 1, 4, 1, 1))
        self.main = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.main(x)


def _three(x: torch.Tensor) -> torch.Tensor:
    return x.repeat(1, 3, 1, 1) if x.shape[1] == 1 else x


class LitAutoencoder(pl.LightningModule):
    def __init__(self, ae: Autoencoder, perceptual: Optional[nn.Module] = None,
                 lr: float = 1e-4, betas: Sequence[float] = (0.5, 0.9),
                 perceptual_weight: float = 1.0, kl_weight: float = 1e-6,
                 sample_posterior: bool = True,
                 disc_weight: float = 0.5, disc_start: int = 20000, disc_layers: int = 3,
                 sample_dir: Optional[str] = None, n_samples: int = 16):
        super().__init__()
        if perceptual_weight > 0 and perceptual is None:
            raise ValueError("perceptual_weight > 0 needs a perceptual module (lpips.LPIPS)")
        self.automatic_optimization = False  # two optimizers (autoencoder, discriminator)
        self.ae = ae
        self.perceptual = perceptual.eval().requires_grad_(False) if perceptual is not None else None
        self.disc = PatchDiscriminator(ae.channels, n_layers=disc_layers) if disc_weight > 0 else None
        self.save_hyperparameters(ignore=["ae", "perceptual"])
        # counts autoencoder steps; trainer.global_step counts the steps of both optimizers
        self.register_buffer("ae_steps", torch.zeros((), dtype=torch.long))
        self._val_samples = None

    def train(self, mode: bool = True):
        super().train(mode)
        if self.perceptual is not None:
            self.perceptual.eval()  # LPIPS has dropout; keep the metric fixed
        return self

    # -------------------------------------------------------------------- losses
    def _lpips(self, x, x_rec) -> torch.Tensor:
        if self.perceptual is None:
            return x.new_zeros(())
        return self.perceptual(_three(x_rec) * 2 - 1, _three(x) * 2 - 1).mean()

    def _nll(self, x, x_rec, kl):
        l1 = (x_rec - x).abs().mean()
        lp = self._lpips(x, x_rec)
        nll = l1 + self.hparams.perceptual_weight * lp
        return nll, self.hparams.kl_weight * kl / x[0].numel(), l1, lp

    def _adaptive_weight(self, nll, g_loss) -> torch.Tensor:
        last = self.ae.last_layer
        g_nll = torch.autograd.grad(nll, last, retain_graph=True)[0]
        g_gan = torch.autograd.grad(g_loss, last, retain_graph=True)[0]
        w = torch.norm(g_nll) / (torch.norm(g_gan) + 1e-4)
        return torch.clamp(w, 0.0, 1e4).detach()

    @property
    def gan_active(self) -> bool:
        return self.disc is not None and int(self.ae_steps) >= self.hparams.disc_start

    # ------------------------------------------------------------------ training
    def training_step(self, batch, batch_idx):
        opts = self.optimizers()
        opt_ae, opt_d = (opts if isinstance(opts, (list, tuple)) else (opts, None))
        x = batch["image"]
        bs = len(x)
        x_rec, kl = self.ae(x, sample_posterior=self.hparams.sample_posterior)
        nll, kl_term, l1, lp = self._nll(x, x_rec, kl)
        loss = nll + kl_term
        logs = {"train/l1": l1, "train/lpips": lp, "train/kl": kl, "train/nll": nll}

        gan = self.gan_active
        if gan:
            g_loss = -self.disc(x_rec * 2 - 1).mean()
            d_weight = self._adaptive_weight(nll, g_loss) * self.hparams.disc_weight
            loss = loss + d_weight * g_loss
            logs.update({"train/g_loss": g_loss, "train/d_weight": d_weight})

        opt_ae.zero_grad(set_to_none=True)
        self.manual_backward(loss)
        opt_ae.step()
        self.ae_steps += 1

        if gan:
            real = self.disc(x.detach() * 2 - 1)
            fake = self.disc(x_rec.detach() * 2 - 1)
            d_loss = 0.5 * (F.relu(1.0 - real).mean() + F.relu(1.0 + fake).mean())
            opt_d.zero_grad(set_to_none=True)
            self.manual_backward(d_loss)
            opt_d.step()
            logs.update({"train/d_loss": d_loss, "train/logits_real": real.mean(),
                         "train/logits_fake": fake.mean()})

        self.log("train/loss", loss, prog_bar=True, batch_size=bs)
        self.log_dict({k: v.detach().float() for k, v in logs.items()}, batch_size=bs)
        return loss

    # ---------------------------------------------------------------- validation
    def validation_step(self, batch, batch_idx):
        x = batch["image"]
        x_rec, kl = self.ae(x, sample_posterior=False)
        nll, _, l1, lp = self._nll(x, x_rec, kl)
        x_c = x_rec.float().clamp(0, 1)
        mse = F.mse_loss(x_c, x.float(), reduction="none").flatten(1).mean(1)
        psnr = (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).mean()
        self.log_dict({"val/l1": l1, "val/lpips": lp, "val/kl": kl, "val/nll": nll,
                       "val/mse": mse.mean(), "val/psnr": psnr},
                      prog_bar=False, batch_size=len(x))
        if batch_idx == 0 and self.hparams.sample_dir:
            n = self.hparams.n_samples
            self._val_samples = torch.cat([x[:n], x_c[:n]]).float().cpu()

    def on_validation_epoch_end(self):
        if self._val_samples is None or self.trainer.sanity_checking:
            return
        from torchvision.utils import save_image

        d = Path(self.hparams.sample_dir)
        d.mkdir(parents=True, exist_ok=True)
        n = len(self._val_samples) // 2
        save_image(self._val_samples, d / f"epoch{self.current_epoch:03d}.png", nrow=n)
        self._val_samples = None

    # ----------------------------------------------------------------- optimizer
    def configure_optimizers(self):
        betas = tuple(float(b) for b in self.hparams.betas)
        opt_ae = torch.optim.Adam(self.ae.parameters(), lr=self.hparams.lr, betas=betas)
        if self.disc is None:
            return opt_ae
        opt_d = torch.optim.Adam(self.disc.parameters(), lr=self.hparams.lr, betas=betas)
        return [opt_ae, opt_d]
