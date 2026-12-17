"""DiME's DDPM: its architecture and diffusion, for images with any number of channels.

Shared by the CF method (wrapper.py) and the training script (train_ddpm.py).
guided-diffusion's `create_model` always builds a 3-channel UNet, so the UNet is built here. With
3 channels it has the same state-dict layout, so DiME's `ddpm-celeba.pt` loads into it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from cf_methods.dime.core.script_util import create_gaussian_diffusion
from cf_methods.dime.core.unet import UNetModel

RELEASED_WEIGHTS = {"celeba": "ddpm-celeba.pt"}  # DiME's release (README.md), in {outputs_root}/dime/


def trained_dir(ctx) -> Path:
    """Where the DDPM we train for a task (train_ddpm.py) is stored, as for COIN and HVAE."""
    return ctx.outputs_root / "dime" / ctx.name / ctx.variant


def weights_path(ctx) -> Path:
    """The DDPM weights DiME uses for a task: DiME's release, shared by the dataset's tasks, or ours."""
    if ctx.dataset in RELEASED_WEIGHTS:
        return ctx.outputs_root / "dime" / RELEASED_WEIGHTS[ctx.dataset]
    return trained_dir(ctx) / "ddpm.pt"

# DiME's README / test.sh (MODEL_FLAGS)
MODEL_FLAGS = dict(image_size=128, attention_resolutions="32,16,8", class_cond=False, diffusion_steps=500,
                   learn_sigma=True, noise_schedule="linear", num_channels=128, num_heads=4, num_res_blocks=2,
                   resblock_updown=True, use_scale_shift_norm=True)

CHANNEL_MULT = {128: (1, 1, 2, 3, 4), 64: (1, 2, 3, 4)}  # create_model's choice per image size


def build_ddpm(n_channels: int, flags: Optional[dict] = None, timestep_respacing: str = "",
               use_fp16: bool = False):
    """(UNet, diffusion) of DiME's architecture for `n_channels`-channel images in [-1, 1].
    `flags` defaults to MODEL_FLAGS; a "channel_mult" such as "1,2" overrides the choice by size."""
    flags = flags or MODEL_FLAGS
    size = flags["image_size"]
    channel_mult = flags.get("channel_mult")
    channel_mult = tuple(int(m) for m in channel_mult.split(",")) if channel_mult else CHANNEL_MULT[size]
    model = UNetModel(
        image_size=size, in_channels=n_channels, model_channels=flags["num_channels"],
        out_channels=2 * n_channels if flags["learn_sigma"] else n_channels,
        num_res_blocks=flags["num_res_blocks"],
        attention_resolutions=tuple(size // int(r) for r in flags["attention_resolutions"].split(",")),
        channel_mult=channel_mult, num_heads=flags["num_heads"], use_fp16=use_fp16,
        use_scale_shift_norm=flags["use_scale_shift_norm"], resblock_updown=flags["resblock_updown"])
    diffusion = create_gaussian_diffusion(steps=flags["diffusion_steps"], learn_sigma=flags["learn_sigma"],
                                          noise_schedule=flags["noise_schedule"],
                                          timestep_respacing=timestep_respacing)
    return model, diffusion


def input_channels(state_dict: dict) -> int:
    """Image channels of a DDPM state dict (from its first convolution)."""
    if "input_blocks.0.0.weight" not in state_dict:
        hint = ("a training checkpoint, not the weights: export them with "
                "`python -m cf_methods.dime.train_ddpm --task <task> --export ema` (or model)"
                if "ema" in state_dict else f"keys start with {list(state_dict)[:3]}")
        raise ValueError(f"not a DDPM state dict: {hint}")
    return int(state_dict["input_blocks.0.0.weight"].shape[1])
