"""COIN's networks (Shvetsov et al., counterfactual inpainting), re-implemented from
github.com/Dmytro-Shvetsov/counterfactual-search (src/models/cgan, the `inpainting_counterfactual_cgan_v2`
model of configs/counterfactual/cf_inpainting_v2.yaml). The upstream repository has no licence file.

    explainer = build_explainer(n_channels=3)
    cf = explainer(x, torch.full((len(x),), INPAINT))      # I_f(x, c), x in [-1, 1]
    same = explainer(x, torch.full((len(x),), IDENTITY))   # should return x

The explainer is a U-Net-like encoder/generator (the residual blocks of Singla et al., 2023, Table 5)
whose generator batch norms are conditioned on c, a bin of M0's probability: 1 (M0 positive) asks
it to inpaint what makes the image positive, 0 to change nothing. Its output is
tanh(generator(x) + x) (upstream `ptb_based`, `skip_add_tanh`). The discriminator (projection
discriminator, also conditioned on c) is only needed for training.

Changes from upstream:
  * the output has as many channels as the image (upstream: always 1, for CT slices);
  * spectral normalization is torch's `spectral_norm` (upstream's SNConv2d also updates its power
    iteration in eval mode, torch's does not: our CFs do not depend on how many were made before);
  * a discriminator block keeps an identity shortcut only when it neither changes channels nor
    downsamples (upstream: whenever the channels match; equal for the default sizes).

Artifact: outputs/coin/{target}/{variant}/ (one COIN per classifier, as it is trained against it)
    model.pt      state_dict of the explainer (encoder + generator)
    config.json   settings of `build_explainer`, training settings and metrics
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm

from robust_gcf.core.task import TaskContext

MODEL_FILE, CONFIG_FILE = "model.pt", "config.json"
IDENTITY, INPAINT = 0, 1  # condition c: bin of M0's p(positive) with 2 bins
N_CONDITIONS = 2

# upstream's configuration (cf_inpainting_v2.yaml), for 256 px CT slices; at 128 px the bottleneck is 4 x 4
DEFAULT_SETTINGS: Dict[str, Any] = {
    "channels": [64, 128, 256, 512, 1024],  # encoder blocks, each halving the size; the generator mirrors them
    "skip_connections": [1, 2, 3, 4],  # generator blocks (0 = bottleneck) that also get the encoder features
    "upsample": "nearest",
}


def coin_dir(ctx: TaskContext) -> Path:
    return ctx.outputs_root / "coin" / ctx.name / ctx.variant


def condition_of(p_positive: torch.Tensor) -> torch.Tensor:
    """Upstream's posterior2bin with 2 bins: 1 (inpaint) where p >= 0.5, else 0 (identity)."""
    return (p_positive.view(-1) >= 0.5).long()


def _xavier(conv: nn.Module, gain: float) -> nn.Module:
    nn.init.xavier_uniform_(conv.weight, gain)
    return conv


def _conv3(c_in: int, c_out: int, bias: bool = False) -> nn.Conv2d:
    return _xavier(nn.Conv2d(c_in, c_out, 3, padding=1, bias=bias), 2 ** 0.5)


def _sn_conv1(c_in: int, c_out: int, bias: bool = False) -> nn.Module:
    return spectral_norm(_xavier(nn.Conv2d(c_in, c_out, 1, bias=bias), 1.0))


def _sn_conv3(c_in: int, c_out: int) -> nn.Module:
    return spectral_norm(_xavier(nn.Conv2d(c_in, c_out, 3, padding=1), 2 ** 0.5))


class ConditionalBatchNorm(nn.Module):
    """Batch norm whose scale and shift are looked up from the condition."""

    def __init__(self, n_features: int, n_conditions: int = N_CONDITIONS):
        super().__init__()
        self.n_features = n_features
        self.bn = nn.BatchNorm2d(n_features, affine=False)
        self.embed = nn.Embedding(n_conditions, 2 * n_features)
        self.embed.weight.data[:, :n_features].normal_(1, 0.02)
        self.embed.weight.data[:, n_features:].zero_()

    def forward(self, x, condition):
        scale, shift = self.embed(condition).chunk(2, dim=1)
        return scale[:, :, None, None] * self.bn(x) + shift[:, :, None, None]


class EncoderBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.shortcut = nn.Sequential(nn.AvgPool2d(2), _sn_conv1(c_in, c_out))
        self.residual = nn.Sequential(
            nn.BatchNorm2d(c_in), nn.ReLU(), nn.AvgPool2d(2), _conv3(c_in, c_out),
            nn.BatchNorm2d(c_out), nn.ReLU(), _conv3(c_out, c_out))

    def forward(self, x):
        return self.shortcut(x) + self.residual(x)


class GeneratorBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, upsample: str):
        super().__init__()
        self.shortcut = nn.Sequential(nn.Upsample(scale_factor=2, mode=upsample), _sn_conv1(c_in, c_out))
        self.norm1, self.norm2 = ConditionalBatchNorm(c_in), ConditionalBatchNorm(c_out)
        self.up = nn.Upsample(scale_factor=2, mode=upsample)
        self.conv1, self.conv2 = _conv3(c_in, c_out), _conv3(c_out, c_out)

    def forward(self, x, condition):
        h = self.conv1(self.up(torch.relu(self.norm1(x, condition))))
        h = self.conv2(torch.relu(self.norm2(h, condition)))
        return self.shortcut(x) + h


class Explainer(nn.Module):
    """I_f(x, c): encoder E and generator G with skip connections, output tanh(G(E(x), c) + x)."""

    def __init__(self, n_channels: int, channels=DEFAULT_SETTINGS["channels"],
                 skip_connections=DEFAULT_SETTINGS["skip_connections"], upsample: str = DEFAULT_SETTINGS["upsample"]):
        super().__init__()
        channels = list(channels)
        self.skip_connections = set(skip_connections)
        if not self.skip_connections <= set(range(1, len(channels))):
            raise ValueError(f"skip_connections must be in 1..{len(channels) - 1}, got {sorted(skip_connections)}")

        first = nn.Conv2d(n_channels, channels[0], 3, padding=1, bias=False)
        nn.init.xavier_normal_(first.weight, 1.0)
        self.stem = nn.Sequential(first, nn.ReLU(), nn.BatchNorm2d(channels[0]))
        self.encoder = nn.ModuleList(EncoderBlock(c_in, c_out) for c_in, c_out in zip(channels[:1] + channels[:-1], channels))

        reverse = channels[::-1]  # encoder features from the bottleneck up
        blocks, c_in = [], reverse[0]
        for i, c_out in enumerate(reverse):
            c_in = c_in + (reverse[i] if i in self.skip_connections else 0)
            blocks.append(GeneratorBlock(c_in, c_out, upsample))
            c_in = c_out
        self.generator = nn.ModuleList(blocks)
        self.head = nn.Sequential(nn.BatchNorm2d(channels[0]), nn.ReLU(),
                                  _xavier(nn.Conv2d(channels[0], n_channels, 3, padding=1), 1.0))

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """x in [-1, 1], condition (B,) of IDENTITY / INPAINT -> image in [-1, 1]."""
        features, h = [], self.stem(x)
        for block in self.encoder:
            h = block(h)
            features.append(h)
        features = features[::-1]
        h = features[0]
        for i, block in enumerate(self.generator):
            if i in self.skip_connections:
                h = torch.cat((h, features[i]), dim=1)
            h = block(h, condition)
        return torch.tanh(self.head(h) + x)


class DiscriminatorBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, downsample: bool, first: bool = False):
        super().__init__()
        pool = nn.AvgPool2d(2) if downsample else nn.Identity()
        if first:
            self.shortcut = nn.Sequential(pool, _sn_conv1(c_in, c_out, bias=True))
        elif c_in == c_out and not downsample:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(_sn_conv1(c_in, c_out, bias=True), pool)
        self.residual = nn.Sequential(nn.Identity() if first else nn.ReLU(), _sn_conv3(c_in, c_out),
                                      nn.ReLU(), _sn_conv3(c_out, c_out), pool)

    def forward(self, x):
        return self.shortcut(x) + self.residual(x)


class Discriminator(nn.Module):
    """Projection discriminator conditioned on c: one realness logit per image."""

    def __init__(self, n_channels: int, channels=DEFAULT_SETTINGS["channels"]):
        super().__init__()
        channels = list(channels) + [channels[-1]]  # upstream: one more block without downsampling
        blocks = [DiscriminatorBlock(n_channels, channels[0], downsample=True, first=True)]
        for i in range(1, len(channels)):
            blocks.append(DiscriminatorBlock(channels[i - 1], channels[i], downsample=i < len(channels) - 1))
        self.blocks = nn.Sequential(*blocks, nn.ReLU())
        self.linear = spectral_norm(_xavier(nn.Linear(channels[-1], 1), 1.0))
        self.embed = nn.Embedding(N_CONDITIONS, channels[-1])
        nn.init.xavier_uniform_(self.embed.weight, 1.0)

    def forward(self, x, condition):
        h = self.blocks(x).sum(dim=(2, 3))  # global sum pooling
        return self.linear(h) + (h * self.embed(condition)).sum(dim=1, keepdim=True)


def _check_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    unknown = set(settings) - set(DEFAULT_SETTINGS)
    if unknown:
        raise ValueError(f"unknown COIN settings {sorted(unknown)}; known: {sorted(DEFAULT_SETTINGS)}")
    return {**DEFAULT_SETTINGS, **settings}


def build_explainer(n_channels: int, **settings) -> Explainer:
    """A new explainer; `settings` override DEFAULT_SETTINGS and are kept in `explainer.settings`."""
    s = _check_settings(settings)
    explainer = Explainer(n_channels, s["channels"], s["skip_connections"], s["upsample"])
    explainer.settings = {"n_channels": n_channels, **s}
    return explainer


def build_discriminator(n_channels: int, **settings) -> Discriminator:
    return Discriminator(n_channels, _check_settings(settings)["channels"])


def save_coin(explainer: Explainer, out_dir, extra: Optional[dict] = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(explainer.state_dict(), out_dir / MODEL_FILE)
    config = {"explainer": explainer.settings, **(extra or {})}
    (out_dir / CONFIG_FILE).write_text(json.dumps(config, indent=2), encoding="utf-8")
    return out_dir


def load_coin(path, map_location="cpu") -> Explainer:
    """Rebuild the explainer from model.pt + config.json, frozen and in eval mode."""
    path = Path(path)
    if not (path / MODEL_FILE).exists():
        raise FileNotFoundError(f"{path / MODEL_FILE} does not exist; train it with "
                                f"python -m cf_methods.coin.train --task <task>")
    settings = dict(json.loads((path / CONFIG_FILE).read_text(encoding="utf-8"))["explainer"])
    explainer = build_explainer(settings.pop("n_channels"), **settings)
    explainer.load_state_dict(torch.load(path / MODEL_FILE, map_location="cpu", weights_only=True))
    explainer = explainer.to(map_location).eval()
    for p in explainer.parameters():
        p.requires_grad_(False)
    return explainer
