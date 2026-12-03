"""Image VAE for latent CF methods (REVISE): the convolutional VAE of torch-vae
(github.com/menzHSE/torch-vae, M. Enzweiler), re-implemented with the same layer names so its
published weights load (`load_torch_vae_weights`). Images in [0, 1], NCHW (the repo convention).

    ae = load_autoencoder("outputs/autoencoders/chestmnist/torch_vae")
    z = ae.encode(x)        # (B, latent_dims): posterior mean
    x_rec = ae.decode(z)    # (B, C, R, R) in [0, 1] (sigmoid output)

Encoder: 3 x [conv 3x3 stride 2 -> BatchNorm -> leaky ReLU] with max_filters / 4, / 2, / 1
filters, flatten, linear heads for the mean and the log-variance. Decoder: linear to
(max_filters, R/8, R/8), 2 x [transposed conv stride 2 -> BatchNorm -> leaky ReLU], transposed
conv, sigmoid. torch-vae fixes R = 64; here any R divisible by 8 (the linear layers grow with R).

Artifact: outputs/autoencoders/{dataset}/{name}/
    model.pt    state_dict
    meta.json   AutoencoderMeta (architecture, dataset, cache, loss, metrics)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from robust_gcf.core.schemas import AutoencoderMeta

MODEL_FILE, META_FILE = "model.pt", "meta.json"


class Encoder(nn.Module):
    def __init__(self, channels: int, latent_dims: int, max_filters: int, resolution: int):
        super().__init__()
        filters = (max_filters // 4, max_filters // 2, max_filters)
        self.conv1 = nn.Conv2d(channels, filters[0], 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(filters[0], filters[1], 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(filters[1], filters[2], 3, stride=2, padding=1)
        self.bn1, self.bn2, self.bn3 = (nn.BatchNorm2d(f) for f in filters)
        flat = max_filters * (resolution // 8) ** 2
        self.proj_mu = nn.Linear(flat, latent_dims)
        self.proj_log_var = nn.Linear(flat, latent_dims)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(mean, log-variance) of the posterior, each (B, latent_dims)."""
        for conv, bn in ((self.conv1, self.bn1), (self.conv2, self.bn2), (self.conv3, self.bn3)):
            x = F.leaky_relu(bn(conv(x)))
        x = torch.flatten(x, 1)
        return self.proj_mu(x), self.proj_log_var(x)


class Decoder(nn.Module):
    def __init__(self, channels: int, latent_dims: int, max_filters: int, resolution: int):
        super().__init__()
        self.start_shape = (max_filters, resolution // 8, resolution // 8)
        self.lin1 = nn.Linear(latent_dims, max_filters * (resolution // 8) ** 2)
        self.conv1 = nn.ConvTranspose2d(max_filters, max_filters // 2, 3, stride=2, padding=1, output_padding=1)
        self.conv2 = nn.ConvTranspose2d(max_filters // 2, max_filters // 4, 3, stride=2, padding=1, output_padding=1)
        self.conv3 = nn.ConvTranspose2d(max_filters // 4, channels, 3, stride=2, padding=1, output_padding=1)
        self.bn1, self.bn2 = nn.BatchNorm2d(max_filters // 2), nn.BatchNorm2d(max_filters // 4)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.lin1(z).view(-1, *self.start_shape)
        x = F.leaky_relu(self.bn1(self.conv1(x)))
        x = F.leaky_relu(self.bn2(self.conv2(x)))
        return torch.sigmoid(self.conv3(x))


class Autoencoder(nn.Module):
    """[0, 1] images of `resolution` px <-> flat latent of `latent_dims`."""

    def __init__(self, channels: int, latent_dims: int = 64, max_filters: int = 128, resolution: int = 64):
        super().__init__()
        if resolution % 8:
            raise ValueError(f"resolution must be divisible by 8, got {resolution}")
        self.channels, self.latent_dims = int(channels), int(latent_dims)
        self.max_filters, self.resolution = int(max_filters), int(resolution)
        self.encoder = Encoder(self.channels, self.latent_dims, self.max_filters, self.resolution)
        self.decoder = Decoder(self.channels, self.latent_dims, self.max_filters, self.resolution)

    def architecture(self) -> Dict[str, int]:
        """The constructor arguments, stored in meta.json."""
        return {"channels": self.channels, "latent_dims": self.latent_dims,
                "max_filters": self.max_filters, "resolution": self.resolution}

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic latent: the posterior mean."""
        return self.encoder(x)[0]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor, sample_posterior: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Training pass: (x_rec, kl), kl of shape (B,): KL to N(0, I) summed over the latent."""
        mu, log_var = self.encoder(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * log_var) if sample_posterior else mu
        kl = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1)
        return self.decode(z), kl

    def freeze(self) -> "Autoencoder":
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self


def load_torch_vae_weights(ae: Autoencoder, path) -> Autoencoder:
    """Load a torch-vae checkpoint (e.g. vae_filters_0128_dims_0064.pth). Its unused `shortcut`
    layers are dropped; everything else must match (64 px, same latent_dims and max_filters)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if ".shortcut" not in k}
    try:
        ae.load_state_dict(state)
    except RuntimeError as e:
        raise ValueError(f"{path} does not fit an autoencoder with {ae.architecture()}: {e}") from None
    return ae


def save_autoencoder(ae: Autoencoder, meta: AutoencoderMeta, out_dir) -> Path:
    from robust_gcf.models.checkpoint import _versions

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(ae.state_dict(), out_dir / MODEL_FILE)
    meta.replace(architecture=ae.architecture(),
                 lib_versions={**_versions(), **meta.lib_versions}).save(out_dir / META_FILE)
    return out_dir


def load_autoencoder(path, map_location="cpu", freeze: bool = True) -> Autoencoder:
    """Rebuild from model.pt + meta.json. Result has `.meta` (AutoencoderMeta); frozen by default."""
    path = Path(path)
    meta = AutoencoderMeta.load(path / META_FILE)
    ae = Autoencoder(**meta.architecture)
    ae.load_state_dict(torch.load(path / MODEL_FILE, map_location="cpu", weights_only=True))
    ae = ae.to(map_location)
    ae.meta = meta
    return ae.freeze() if freeze else ae.eval()
