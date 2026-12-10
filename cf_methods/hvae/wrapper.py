"""HVAE (VAEX) as a `CFMethod`: one pass of a hierarchical VAE conditioned on M0's probability.

Per batch (upstream `generate_counterfactual`): encode the image under the target condition
(class negative), set the conditioned channel of the top latent to the target's prior mean, and
decode; `relaxation` weighs the posterior shifts of the lower latents (squared at each stage):
1 keeps the most of the image, 0 decodes from the priors alone. Upstream reports 1.0, 0.8, 0.6,
0.4, 0.2. The latents are sampled (with the standard deviation divided by 3), so CFs depend on
the seed `generate_cfs` sets. No optimization and no classifier call: M0 only conditioned the
training (cf_methods/hvae/train.py).

Needs outputs/hvae/{target}/{variant}/ (model.pt, config.json) from cf_methods/hvae/train.py.
"""
from __future__ import annotations

import torch

from cf_methods.hvae.model import TARGET_CLASS, classifier_log_probs, from_vaex, hvae_dir, load_hvae, to_vaex
from cf_methods.hvae.vaex.data.structures import Inputs
from robust_gcf.cf.base import CFMethod


def build_method(**settings) -> "HVAE":
    return HVAE(**settings)


class HVAE(CFMethod):
    name = "hvae"
    value_range = "01"
    stochastic = True  # samples the latents

    def __init__(self, relaxation: float = 1.0):
        if not 0 <= relaxation <= 1:
            raise ValueError(f"relaxation must be in [0, 1], got {relaxation}")
        self.relaxation = float(relaxation)

    def setup(self, ctx, classifier, device) -> None:
        super().setup(ctx, classifier, device)
        self._vaex = load_hvae(hvae_dir(ctx), map_location=device)
        self._condition = ctx.method_classifier("01", two_class=True, device=device)  # as in training

    @torch.no_grad()
    def generate_batch(self, x):
        image = to_vaex(x, self._vaex.settings["x_dim"])
        cfs = self._vaex.generate_counterfactual(image, TARGET_CLASS, self.relaxation).recon
        return from_vaex(cfs.float(), x.shape[-1])

    @torch.no_grad()
    def reconstruct(self, x):
        """The HVAE's reconstruction under M0's own probability (its training objective),
        latents sampled as for the CFs."""
        image = to_vaex(x, self._vaex.settings["x_dim"])
        recon = self._vaex(Inputs(image, log_probs=classifier_log_probs(self._condition, x))).recon
        return from_vaex(recon.float(), x.shape[-1])
