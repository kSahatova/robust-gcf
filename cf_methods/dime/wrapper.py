"""DiME (Jeanneret et al., ACCV 2022) as a `CFMethod`: counterfactuals by classifier-guided diffusion.

Per batch, as DiME's main.py: noise the image to step `start_step` (tau) of the respaced chain,
then denoise it back while each step is guided by the gradient of
    classifier loss (scaled by s) + l1_loss * |z_t - x| + perceptual_weight * VGG-19 distance,
taken on a clean estimate x_t that a full unguided denoising of z_t gives at every step
(so one CF costs about tau^2 / 2 UNet passes). Images that M0 does not yet call negative are
retried with the next scale in `classifier_scales`.

Changes for this pipeline:
  * the classifier is M0 (ThresholdCentered: logit 0 is its decision threshold), not DiME's
    CelebA DenseNet; as in DiME it takes [-1, 1] images and returns one logit per image;
  * the target is always the negative class (CFs go positive -> negative), not 1 - prediction;
  * fp16 only on CUDA.

Needs {outputs_root}/dime/ddpm-celeba.pt (see README.md). CelebA only.
The vendored code is in core/ (DiME and OpenAI's guided-diffusion, MIT: LICENSE, core/LICENSE).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import nn

from cf_methods.dime.core.sample_utils import (PerceptualLoss, clean_class_cond_fn, dist_cond_fn,
                                               get_DiME_iterative_sampling)
from cf_methods.dime.core.script_util import create_model_and_diffusion, model_and_diffusion_defaults
from robust_gcf.cf.base import CFMethod
from robust_gcf.core.task import TaskContext

DDPM_WEIGHTS = {
    "celeba": "ddpm-celeba.pt",
    "chestmnist": "ddpm-chestmnist.pt",
}

# DiME's README / test.sh (MODEL_FLAGS and SAMPLE_FLAGS)
MODEL_FLAGS = dict(image_size=128, attention_resolutions="32,16,8", class_cond=False, diffusion_steps=500,
                   learn_sigma=True, noise_schedule="linear", num_channels=128, num_heads=4, num_res_blocks=2,
                   resblock_updown=True, use_scale_shift_norm=True)


def build_method(**settings) -> "DiME":
    return DiME(**settings)


def weights_path(ctx: TaskContext) -> Path:
    """The DDPM weights, shared by all targets of the dataset."""
    if ctx.dataset != "celeba":
            raise NotImplementedError(f"DiME has no diffusion model for {ctx.dataset}")
    return ctx.outputs_root / "dime" / DDPM_WEIGHTS[ctx.dataset]


class FlatLogit(nn.Module):
    """M0's logit as shape (B,), the shape DiME's guidance expects."""

    def __init__(self, classifier: nn.Module):
        super().__init__()
        self.classifier = classifier

    def forward(self, x):
        return self.classifier(x).view(-1)


class DiME(CFMethod):
    name = "dime"
    stochastic = True  # forward noising and DDPM sampling
    value_range = "-11"
    resolution = 128

    def __init__(self, start_step: int = 60, classifier_scales: Sequence[float] = (8, 10, 15),
                 l1_loss: float = 0.05, perceptual_weight: float = 30.0, perceptual_layer: int = 18,
                 use_logits: bool = True, timestep_respacing: int = 200, use_sampling_on_x_t: bool = True):
        """Defaults: DiME's README (S=60, CLASS_SCALES=8,10,15, L1=0.05, PERC=30, LAYER=18,
        USE_LOGITS=True, --timestep_respacing 200, --use_sampling_on_x_t True)."""
        if not 0 < start_step <= timestep_respacing:
            raise ValueError(f"start_step must be in (0, timestep_respacing], got {start_step}")
        if isinstance(classifier_scales, str):  # "8,10,15", as DiME's command line
            classifier_scales = [float(s) for s in classifier_scales.split(",")]
        if not classifier_scales:
            raise ValueError("classifier_scales must not be empty")
        self.start_step, self.timestep_respacing = int(start_step), int(timestep_respacing)
        self.classifier_scales = [float(s) for s in classifier_scales]
        self.l1_loss, self.use_logits = float(l1_loss), bool(use_logits)
        self.perceptual_weight, self.perceptual_layer = float(perceptual_weight), int(perceptual_layer)
        self.use_sampling_on_x_t = bool(use_sampling_on_x_t)

    def config(self):
        return {**super().config(), "classifier_scales": self.classifier_scales}

    def setup(self, ctx, classifier, device) -> None:
        super().setup(ctx, classifier, device)
        weights = weights_path(ctx)
        if not weights.exists():
            raise FileNotFoundError(f"{weights} does not exist; download ddpm-celeba.pt "
                                    f"(see cf_methods/dime/README.md)")
        self.load_models(torch.load(weights, map_location="cpu", weights_only=True), classifier, device)

    def load_models(self, state_dict, classifier, device) -> None:
        """Everything but reading the checkpoint (tests pass a small random model's state)."""
        use_fp16 = torch.device(device).type == "cuda"
        self._model, self._diffusion = self.create_model(use_fp16=use_fp16)
        self._model.load_state_dict(state_dict)
        self._model.to(device).eval()
        if use_fp16:
            self._model.convert_to_fp16()
        for p in classifier.parameters():
            p.requires_grad_(False)
        self.classifier = FlatLogit(classifier).eval()
        self._perceptual = None
        if self.perceptual_weight:
            self._perceptual = PerceptualLoss(layer=self.perceptual_layer, c=self.perceptual_weight).to(device).eval()
        self._sample = get_DiME_iterative_sampling(use_sampling=self.use_sampling_on_x_t)

    def create_model(self, use_fp16: bool = False, **overrides):
        flags = {**model_and_diffusion_defaults(), **MODEL_FLAGS, "use_fp16": use_fp16,
                 "timestep_respacing": str(self.timestep_respacing), **overrides}
        return create_model_and_diffusion(**flags)

    def _model_fn(self, x, t, y=None):
        return self._model(x, t, None)  # unconditional DDPM (class_cond False)

    def generate_batch(self, x):
        n, device = len(x), x.device
        target = torch.zeros(n, dtype=torch.long, device=device)
        t = torch.full((n,), self.start_step, dtype=torch.long, device=device)
        noisy = self._diffusion.q_sample(x, t)

        cf = x.clone()
        flipped = torch.zeros(n, dtype=torch.bool, device=device)
        scale_used = [None] * n
        for scale in self.classifier_scales:
            todo = ~flipped
            cfs, _, _ = self._sample(
                self._diffusion, self._model_fn, x[todo].shape, self.start_step, x[todo], t[todo],
                z_t=noisy[todo], clip_denoised=True, model_kwargs={"y": target[todo]}, device=device,
                class_grad_fn=clean_class_cond_fn,
                class_grad_kwargs={"y": target[todo], "classifier": self.classifier, "s": scale,
                                   "use_logits": self.use_logits},
                dist_grad_fn=dist_cond_fn,
                dist_grad_kargs={"l1_loss": self.l1_loss, "l2_loss": 0.0, "l_perc": self._perceptual},
                is_x_t_sampling=False)
            with torch.no_grad():
                now_flipped = self.classifier(cfs) <= 0  # DiME: target == (logit > 0), target 0
            cf[todo] = cfs.float()
            for i, f in zip(todo.nonzero().flatten().tolist(), now_flipped.tolist()):
                if f:
                    scale_used[i] = scale
            flipped[todo] = now_flipped
            if flipped.all():
                break
        extras = [{"found": scale is not None, "classifier_scale": scale} for scale in scale_used]
        return cf.clamp(-1, 1), extras
