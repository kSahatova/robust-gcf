"""Glue between the vendored VAEX model (cf_methods/hvae/vaex) and this repository.

    vaex = build_vaex(n_channels=3)                 # upstream's CelebA settings, 129 px
    log_probs = classifier_log_probs(classifier, x) # condition: M0's [log p(neg), log p(pos)]
    outputs = vaex(Inputs(to_vaex(x), log_probs=log_probs))

Classes are [negative, positive] (labels 0 and 1), so the condition VAEX reads is the centered
p(negative), and the CF target of this repository (label 0) is VAEX's class 0.

Resolution: each transposed convolution of VAEX maps n -> 2n - 1 pixels, so the image size
must be 2^k + 1 (upstream: 129). Our caches are 128 px: `to_vaex` upsamples to 129, and
`from_vaex` resizes back. M0 always sees the original 128 px images.

Artifact: outputs/hvae/{target}/{variant}/ (one HVAE per classifier, as it is conditioned on it)
    model.pt      state_dict of the VAEX
    config.json   settings of `build_vaex` (rebuilds the model), training settings and metrics
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from cf_methods.hvae.vaex.config.experiment import Experiment
from cf_methods.hvae.vaex.config.options import InferenceBlock, Models
from cf_methods.hvae.vaex.config.torch import get_activation_cls, get_norm_cls
from cf_methods.hvae.vaex.module.autoencoders import VAEX
from robust_gcf.core.task import TaskContext

MODEL_FILE, CONFIG_FILE = "model.pt", "config.json"
CLASSES = ("negative", "positive")  # label 0, label 1
TARGET_CLASS = 0  # CFs go positive -> negative

# upstream's configuration (VAEX commit 6ca37c4, CelebA)
DEFAULT_SETTINGS: Dict[str, Any] = {
    "x_dim": 129,
    "h_dims": [16, 32, 64, 128, 256, 512],
    "k_dims": [3] * 5,
    "strides": [2] * 5,
    "paddings": [1] * 5,
    "depths": [1] * 5,
    "z_dims": [1, 2, 4, 8, 16, 32],
    "act": "Hardswish",
    "norm": "BatchNorm2d",
    "bn_momentum": 0.2,
    "bn_eps": 1e-6,
    "inference_block": "adain",
    "centering_steps": 2,
    "eval_std_divisor": 3.0,
    "prior_scale": 5.0,
}


def hvae_dir(ctx: TaskContext) -> Path:
    return ctx.outputs_root / "hvae" / ctx.name / ctx.variant


def build_vaex(n_channels: int, **settings) -> VAEX:
    """A new VAEX; `settings` override DEFAULT_SETTINGS. They are kept in `vaex.settings`."""
    unknown = set(settings) - set(DEFAULT_SETTINGS)
    if unknown:
        raise ValueError(f"unknown VAEX settings {sorted(unknown)}; known: {sorted(DEFAULT_SETTINGS)}")
    s = {**DEFAULT_SETTINGS, **settings}
    n_stages = len(s["strides"])
    if (s["x_dim"] - 1) % 2 ** n_stages:
        raise ValueError(f"x_dim must be 2^k + 1 with 2^k divisible by 2^{n_stages}, got {s['x_dim']}")

    architecture = SimpleNamespace(
        h_dims=tuple(s["h_dims"]), k_dims=tuple(s["k_dims"]), strides=tuple(s["strides"]),
        paddings=tuple(s["paddings"]), depths=tuple(s["depths"]),
        act_cls=get_activation_cls(s["act"]), norm_cls=get_norm_cls(s["norm"]),
        bn_momentum=s["bn_momentum"], bn_eps=s["bn_eps"], inference_block=InferenceBlock(s["inference_block"]))
    config = SimpleNamespace(
        data=SimpleNamespace(x_dim=s["x_dim"], n_channels=n_channels, dataset=SimpleNamespace(classes=CLASSES)),
        autoencoder=SimpleNamespace(
            model=SimpleNamespace(name=Models.VAEX, architecture=architecture, z_dims=tuple(s["z_dims"]),
                                  centering_steps=s["centering_steps"], eval_std_divisor=s["eval_std_divisor"]),
            objective=SimpleNamespace(prior_scale=s["prior_scale"])))
    with Experiment.use_config(config):
        vaex = VAEX()
    vaex.settings = {"n_channels": n_channels, **s}
    return vaex


def to_vaex(x: torch.Tensor, x_dim: int = DEFAULT_SETTINGS["x_dim"]) -> torch.Tensor:
    """[0, 1] images at any size -> x_dim px."""
    if x.shape[-1] == x_dim:
        return x
    return F.interpolate(x, size=(x_dim, x_dim), mode="bicubic", align_corners=False).clamp(0, 1)


def from_vaex(x: torch.Tensor, size: int) -> torch.Tensor:
    """VAEX images -> `size` px."""
    if x.shape[-1] == size:
        return x
    return F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)


@torch.no_grad()
def classifier_log_probs(classifier: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """(B, 2) [log p(negative), log p(positive)] from M0 as `ctx.method_classifier("01", True)`."""
    return F.log_softmax(classifier(x).float(), dim=1)


def save_hvae(vaex: VAEX, out_dir, extra: Optional[dict] = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(vaex.state_dict(), out_dir / MODEL_FILE)
    config = {"vaex": vaex.settings, **(extra or {})}
    (out_dir / CONFIG_FILE).write_text(json.dumps(config, indent=2), encoding="utf-8")
    return out_dir


def load_hvae(path, map_location="cpu") -> VAEX:
    """Rebuild from model.pt + config.json, frozen and in eval mode."""
    path = Path(path)
    if not (path / MODEL_FILE).exists():
        raise FileNotFoundError(f"{path / MODEL_FILE} does not exist; train it with "
                                f"python -m cf_methods.hvae.train --task <task>")
    config = json.loads((path / CONFIG_FILE).read_text(encoding="utf-8"))
    settings = dict(config["vaex"])
    vaex = build_vaex(settings.pop("n_channels"), **settings)
    vaex.load_state_dict(torch.load(path / MODEL_FILE, map_location="cpu", weights_only=True))
    vaex = vaex.to(map_location).eval()
    for p in vaex.parameters():
        p.requires_grad_(False)
    return vaex
