"""Image VAE for latent CF methods (REVISE): Hugging Face `diffusers` AutoencoderKL (the Stable
Diffusion autoencoder, diagonal-Gaussian latent). Images in [0, 1], NCHW (the repo convention).

    ae = load_autoencoder("outputs/autoencoders/celeba/kl_f8")
    z = ae.encode(x)        # (B, C, h, w): posterior mean
    x_rec = ae.decode(z)    # (B, channels, R, R), approximately [0, 1], not clamped

Artifact: outputs/autoencoders/{dataset}/{name}/
    hf/         diffusers `save_pretrained` (config.json + safetensors): loadable by diffusers alone
    meta.json   AutoencoderMeta (dataset, cache, latent shape, loss weights, metrics)

`diffusers` is imported lazily, so `robust_gcf.models` keeps working without it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import torch
from torch import nn

from robust_gcf.core.schemas import AutoencoderMeta

HF_DIR, META_FILE = "hf", "meta.json"


def _hf_class():
    from diffusers import AutoencoderKL

    return AutoencoderKL


class Autoencoder(nn.Module):
    """[0, 1] images <-> latent. Wraps a diffusers model, which works on [-1, 1].

    `channels` is the data's channel count. A 3-channel network (e.g. a pretrained RGB model)
    takes 1-channel images replicated to 3 channels and returns the channel mean.
    """

    def __init__(self, net: nn.Module, channels: int):
        super().__init__()
        self.net, self.channels = net, int(channels)
        net_ch = int(net.config.in_channels)
        if self.channels != net_ch and not (self.channels == 1 and net_ch == 3):
            raise ValueError(f"{channels}-channel data cannot use a {net_ch}-channel network")

    # ------------------------------------------------------------------ ranges
    def _to_net(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {x.shape[1]}")
        x = x * 2.0 - 1.0
        return x.repeat(1, 3, 1, 1) if self.channels == 1 and self.net.config.in_channels == 3 else x

    def _from_net(self, y: torch.Tensor) -> torch.Tensor:
        if self.channels == 1 and y.shape[1] == 3:
            y = y.mean(1, keepdim=True)
        return (y + 1.0) / 2.0

    # --------------------------------------------------------------- interface
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic latent: the posterior mean."""
        return self.net.encode(self._to_net(x)).latent_dist.mean

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self._from_net(self.net.decode(z).sample)

    def forward(self, x: torch.Tensor, sample_posterior: bool = False
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Training pass: (x_rec, kl), kl = per-image KL to N(0, I) summed over latent dims,
        averaged over the batch."""
        post = self.net.encode(self._to_net(x)).latent_dist
        z = post.sample() if sample_posterior else post.mean
        return self._from_net(self.net.decode(z).sample), post.kl().mean()

    @property
    def last_layer(self) -> torch.Tensor:
        """Decoder output conv weight (adaptive GAN weight, as in taming / LDM)."""
        return self.net.decoder.conv_out.weight

    @torch.no_grad()
    def latent_shape(self, resolution: int) -> Tuple[int, ...]:
        p = next(self.parameters())
        x = torch.zeros(1, self.channels, resolution, resolution, device=p.device, dtype=p.dtype)
        return tuple(self.encode(x).shape[1:])

    def freeze(self) -> "Autoencoder":
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self


def build_autoencoder(channels: int, block_out_channels: Sequence[int] = (128, 256, 512, 512),
                      layers_per_block: int = 2, latent_channels: int = 4, norm_num_groups: int = 32,
                      pretrained: Optional[str] = None, pretrained_subfolder: Optional[str] = None,
                      ) -> Autoencoder:
    """A new autoencoder. Downsampling factor = 2 ** (len(block_out_channels) - 1).

    pretrained: a Hugging Face repo id or local folder (e.g. "stabilityai/sd-vae-ft-mse");
    its weights and architecture replace the other arguments.
    """
    cls = _hf_class()
    if pretrained:
        return Autoencoder(cls.from_pretrained(pretrained, subfolder=pretrained_subfolder), channels)
    n = len(block_out_channels)
    kw = dict(in_channels=channels, out_channels=channels,
              down_block_types=("DownEncoderBlock2D",) * n, up_block_types=("UpDecoderBlock2D",) * n,
              block_out_channels=tuple(int(c) for c in block_out_channels),
              layers_per_block=int(layers_per_block), latent_channels=int(latent_channels),
              norm_num_groups=int(norm_num_groups))
    return Autoencoder(cls(**kw), channels)


def save_autoencoder(ae: Autoencoder, meta: AutoencoderMeta, out_dir) -> Path:
    from robust_gcf.models.checkpoint import _versions

    out_dir = Path(out_dir)
    if meta.channels != ae.channels:
        raise ValueError("meta and autoencoder disagree on channels")
    ae.net.save_pretrained(out_dir / HF_DIR, safe_serialization=True)
    versions = _versions()
    try:
        import diffusers

        versions["diffusers"] = diffusers.__version__
    except ImportError:  # pragma: no cover
        pass
    meta.replace(lib_versions={**versions, **meta.lib_versions}).save(out_dir / META_FILE)
    return out_dir


def load_autoencoder(path, map_location="cpu", freeze: bool = True) -> Autoencoder:
    """Rebuild from hf/ + meta.json. Result has `.meta` (AutoencoderMeta); frozen by default."""
    path = Path(path)
    meta = AutoencoderMeta.load(path / META_FILE)
    ae = Autoencoder(_hf_class().from_pretrained(path / HF_DIR), meta.channels).to(map_location)
    ae.meta = meta
    return ae.freeze() if freeze else ae.eval()
