"""VAEX's training loss, ported from upstream src/lib/objectives.py (GPL-3.0) without drytorch:

    loss = NLL + c_kld * KLD_FB

NLL: Gaussian negative log-likelihood with one variance per pixel and channel. The variance is
a running estimate of the squared error, updated in training only:
    variance <- momentum * variance + (1 - momentum) * batch mean of the squared error
(it starts at the squared error of the first training batch).

KLD_FB: the KL divergence of each latent coordinate, smoothed by free bits,
    softplus(2 KL - 2 freebits) + 2 freebits   (halved when reduced)
summed over coordinates and latents, averaged over the batch. KLD is the plain divergence.
"""
from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch import nn

from cf_methods.hvae.vaex.data.structures import Outputs


class GaussianNLL(nn.Module):
    """The running variance is a buffer, so it is saved in Lightning checkpoints."""

    def __init__(self, image_shape, momentum: float = 0.9):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("variance", torch.ones(image_shape))
        self.register_buffer("initialized", torch.tensor(False))

    def forward(self, recon: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        squared_error = F.mse_loss(recon.float(), target.float(), reduction="none")
        batch_variance = squared_error.mean(0).detach()
        training = torch.is_grad_enabled()
        if training and not self.initialized:
            self.variance.copy_(batch_variance)
            self.initialized.fill_(True)
        # before the first training batch (e.g. Lightning's sanity check) only the batch is known
        variance = self.variance.clone() if self.initialized else batch_variance
        nll = 0.5 * (squared_error / variance + variance.log()).mean(0).sum()
        nll = nll + 0.5 * math.log(2 * math.pi) * variance.numel()
        if training:
            self.variance.copy_(self.momentum * variance + (1 - self.momentum) * batch_variance)
        return {"nll": nll, "mse": squared_error.mean()}


def divergences(outputs: Outputs) -> List[torch.Tensor]:
    """2 x KL per coordinate: the top latent against its conditioned prior, then each stage."""
    mu, log_var, prior_mu = outputs.mu[0].float(), outputs.log_var[0].float(), outputs.prior_mu.float()
    result = [-1 - log_var + log_var.exp() + (mu - prior_mu) ** 2]
    for d_mu, d_log_var, prior_log_var in zip(outputs.mu[1:], outputs.log_var[1:], outputs.prior_log_var,
                                              strict=True):
        d_mu, d_log_var, prior_log_var = d_mu.float(), d_log_var.float(), prior_log_var.float()
        result.append(-1 - d_log_var + d_log_var.exp() + d_mu ** 2 / prior_log_var.exp())
    return result


def free_bits_kld(outputs: Outputs, freebits: float = 1.0) -> Dict[str, torch.Tensor]:
    def reduce(d):
        return 0.5 * d.mean(dim=0).sum()

    def smooth(d):
        return F.softplus(d - 2 * freebits) + 2 * freebits

    terms = divergences(outputs)
    return {"kld": sum(reduce(d) for d in terms), "kld_fb": sum(reduce(smooth(d)) for d in terms)}
