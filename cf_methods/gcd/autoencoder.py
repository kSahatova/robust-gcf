"""The diffusion autoencoder (DiffAE) used by GCD. Images are in [-1, 1], NCHW, at the network's
own resolution (`autoencoder.image_size`: 128 for CelebA, 224 for CheXpert).

    weights, config = AUTOENCODERS["celeba"]
    autoencoder = load_autoencoder("outputs/gcd/" + weights, device, config)
    semantic = autoencoder.encode(x)              # (B, 512): what the image shows
    noise = autoencoder.invert(x, semantic)       # (B, C, R, R): the remaining detail (DDIM inversion)
    x_rec = autoencoder.render(noise, semantic)   # decode; GCD edits `semantic` before this call

The network (diffae/) is copied unchanged from the GCD repository; see README.md.
"""
from __future__ import annotations

import torch
from safetensors.torch import load_file
from torch import nn

from cf_methods.gcd.diffae.model import BeatGANsAutoencConfig

# step counts of the upstream configs; they must divide DIFFUSION_STEPS
ENCODE_STEPS, RENDER_STEPS, DIFFUSION_STEPS = 250, 100, 1000


def celeba128_config() -> BeatGANsAutoencConfig:
    """Upstream's `celeba128_autoenc`."""
    return BeatGANsAutoencConfig(
        image_size=128, model_channels=128, channel_mult=(1, 1, 2, 3, 4),
        enc_channel_mult=(1, 1, 2, 3, 4, 4), enc_pool="adaptivenonzero", resnet_two_cond=True)


def chexpert224_config() -> BeatGANsAutoencConfig:
    """The authors' CheXpert DiffAE: grayscale, 224 px, DiffAE's FFHQ-256 layout. Read off the
    checkpoint's tensor shapes (it loads strictly); attention only in the middle blocks."""
    return BeatGANsAutoencConfig(
        image_size=224, in_channels=1, out_channels=1, model_channels=128, channel_mult=(1, 1, 2, 2, 4, 4),
        enc_channel_mult=(1, 1, 2, 2, 4, 4, 4), enc_pool="adaptivenonzero", resnet_two_cond=True)


# dataset -> (weights file in outputs/gcd/, network config)
AUTOENCODERS = {
    "celeba": ("celeba128_autoenc.safetensors", celeba128_config),
    "chestmnist": ("chexpert224_autoenc.safetensors", chexpert224_config),
}


def load_autoencoder(weights_path, device="cpu", config=celeba128_config) -> "DiffusionAutoencoder":
    """`weights_path`: safetensors file written by convert_checkpoint.py; `config` builds its network."""
    config = config()
    network = config.make_model()
    network.load_state_dict(load_file(str(weights_path)))
    return DiffusionAutoencoder(network, config.image_size).to(device)


class DiffusionAutoencoder(nn.Module):
    def __init__(self, network: nn.Module, image_size: int):
        super().__init__()
        self.network = network.eval().requires_grad_(False)
        self.image_size = image_size  # images given to encode/invert must have this size
        betas = torch.linspace(1e-4, 0.02, DIFFUSION_STEPS, dtype=torch.float64)
        self.register_buffer("alphas_cumprod", torch.cumprod(1 - betas, dim=0), persistent=False)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.network.encoder(x)

    @torch.no_grad()
    def invert(self, x: torch.Tensor, semantic: torch.Tensor, steps: int = ENCODE_STEPS) -> torch.Tensor:
        """Deterministic DDIM from image to noise."""
        timesteps, alphas = self._schedule(steps)
        next_alphas = torch.cat([alphas[1:], alphas.new_zeros(1)])
        for timestep, alpha, next_alpha in zip(timesteps, alphas, next_alphas):
            x = self._ddim_step(x, semantic, timestep, alpha, next_alpha)
        return x

    @torch.no_grad()
    def render(self, noise: torch.Tensor, semantic: torch.Tensor, steps: int = RENDER_STEPS) -> torch.Tensor:
        """Deterministic DDIM from noise to image."""
        timesteps, alphas = self._schedule(steps)
        previous_alphas = torch.cat([alphas.new_ones(1), alphas[:-1]])
        x = noise
        for timestep, alpha, previous_alpha in zip(
                timesteps.flip(0), alphas.flip(0), previous_alphas.flip(0)):
            x = self._ddim_step(x, semantic, timestep, alpha, previous_alpha)
        return x

    def _schedule(self, steps: int):
        """Evenly spaced timesteps (ascending) and their cumulative alphas."""
        if DIFFUSION_STEPS % steps:
            raise ValueError(f"steps must divide {DIFFUSION_STEPS}, got {steps}")
        timesteps = torch.arange(0, DIFFUSION_STEPS, DIFFUSION_STEPS // steps,
                                 device=self.alphas_cumprod.device)
        return timesteps, self.alphas_cumprod[timesteps]

    def _ddim_step(self, x, semantic, timestep, alpha, target_alpha):
        """Move x from noise level `alpha` to `target_alpha` (up or down)."""
        predicted_noise = self._predict_noise(x, semantic, timestep)
        # computed in float64, then cast: alpha is very close to 0 or 1 at the ends of the schedule
        to_clean, noise_scale = (1 / alpha).sqrt().float(), (1 / alpha - 1).sqrt().float()
        clean = (to_clean * x - noise_scale * predicted_noise).clamp(-1, 1)
        noise = (to_clean * x - clean) / noise_scale  # consistent with the clamped estimate
        return target_alpha.sqrt().float() * clean + (1 - target_alpha).sqrt().float() * noise

    def _predict_noise(self, x, semantic, timestep):
        t = timestep.expand(len(x))
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
            return self.network(x=x, t=t, cond=semantic).pred.float()
