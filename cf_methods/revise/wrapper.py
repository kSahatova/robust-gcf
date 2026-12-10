"""REVISE (Joshi et al. 2019) as a `CFMethod`: gradient descent on each image's VAE latent.

Adapted from our earlier CARLA-based `Revise` class (model.py): same loss, optimizers, defaults
and choice of the CF. Changes for this pipeline:
  * images are explained in order, a batch at a time (no shuffled DataLoader of batch size 1);
  * validity: M0's centered logit z' is at most -log(c / (1 - c)) for `target_confidence` c,
    instead of `argmax` over one logit (always 0, so nothing was ever valid);
  * the BCE target is the negative class (CFs go positive -> negative), not [[0, 1]];
  * the distance is the *mean* absolute pixel difference, not the L1 sum, so `distance_weight`
    (REVISE's lambda) does not depend on the image size;
  * an image without a valid iterate returns its last iterate (`found` False in its extras),
    instead of an empty list;
  * the VAE is the dataset's torch-vae model from outputs/autoencoders/ (scripts/train_autoencoder.py);
    REVISE works at the VAE's resolution (e.g. 64 px for torch-vae's CelebA weights): the runner
    feeds the factuals at that resolution and scales the CFs back to the evaluation set's.

Per image: start at the encoder mean z = E(x); for `max_iter` steps minimize

    BCEWithLogits(z'(G(z)), 0) + distance_weight * mean |G(z) - reference|

Every iterate that is valid is a candidate; the candidate with the lowest loss is the CF.
The images of a batch are optimized together with their losses summed, so each latent gets the
same updates as it would alone (Adam and RMSprop work element-wise, all networks are in eval mode).
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from robust_gcf.cf.base import CFMethod
from robust_gcf.core.paths import autoencoder_dir
from robust_gcf.models.autoencoder import META_FILE, load_autoencoder

DISTANCE_TO = ("input", "reconstruction")
OPTIMIZERS = {"adam": torch.optim.Adam, "rmsprop": torch.optim.RMSprop}


def find_autoencoder(outputs_root, dataset: str) -> str:
    """The name of the dataset's only VAE in outputs/autoencoders/{dataset}/."""
    folder = autoencoder_dir(outputs_root, dataset, "unused").parent
    names = sorted(meta.parent.name for meta in folder.glob(f"*/{META_FILE}"))
    if not names:
        raise FileNotFoundError(f"no VAE in {folder}; train one with scripts/train_autoencoder.py "
                                f"dataset={dataset} (or import weights, see cf_methods/revise/README.md)")
    if len(names) > 1:
        raise ValueError(f"several VAEs for {dataset}: {', '.join(names)}; "
                         f"choose one with --method-config autoencoder=NAME")
    return names[0]


def build_method(**settings) -> "REVISE":
    return REVISE(**settings)


class REVISE(CFMethod):
    name = "revise"
    value_range = "01"

    def __init__(self, autoencoder: Optional[str] = None, distance_weight: float = 1.0, target_confidence: float = 0.5,
                 distance_to: str = "input", optimizer: str = "adam", lr: float = 0.5, max_iter: int = 1000):
        """autoencoder: name of the VAE in outputs/autoencoders/{dataset}/; None: the only one there.
        distance_to: "input" (the factual x) or "reconstruction" (G(E(x)), which does not
        count the VAE's own reconstruction error as part of the change)."""
        if distance_to not in DISTANCE_TO:
            raise ValueError(f"distance_to must be one of {DISTANCE_TO}, got {distance_to!r}")
        if optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {tuple(OPTIMIZERS)}, got {optimizer!r}")
        if not 0 < target_confidence < 1:
            raise ValueError(f"target_confidence must be in (0, 1), got {target_confidence}")
        self.autoencoder, self.distance_to = autoencoder, distance_to
        self.distance_weight, self.target_confidence = distance_weight, target_confidence
        self.optimizer, self.lr, self.max_iter = optimizer, lr, max_iter

    def setup(self, ctx, classifier, device) -> None:
        super().setup(ctx, classifier, device)
        for parameter in classifier.parameters():
            parameter.requires_grad_(False)  # only the latents are optimized

        if self.autoencoder is None:
            self.autoencoder = find_autoencoder(ctx.outputs_root, ctx.dataset)  # recorded in config.json
        path = autoencoder_dir(ctx.outputs_root, ctx.dataset, self.autoencoder)
        if not (path / META_FILE).exists():
            raise FileNotFoundError(f"no VAE at {path}; train it with scripts/train_autoencoder.py "
                                    f"dataset={ctx.dataset} autoencoder={self.autoencoder}")
        self._autoencoder = load_autoencoder(path, map_location=device)
        meta = self._autoencoder.meta
        if meta.crop != ctx.crop:
            raise ValueError(f"VAE trained on the {meta.crop!r} crop, M0 on {ctx.crop!r}")
        self.resolution = meta.cache_resolution  # the runner feeds the factuals at this resolution

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self._autoencoder.decode(z).clamp(0, 1)

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """decode(encoder mean): where the optimisation starts."""
        return self.decode(self._autoencoder.encode(x))

    def compute_loss(self, cf: torch.Tensor, reference: torch.Tensor):
        """(loss, centered logit, distance), each of shape (B,): one value per image."""
        logit = self.classifier(cf).view(-1)
        classification = F.binary_cross_entropy_with_logits(logit, torch.zeros_like(logit), reduction="none")
        distance = (cf - reference).abs().flatten(1).mean(1)
        return classification + self.distance_weight * distance, logit, distance

    def generate_batch(self, x):
        with torch.no_grad():
            start = self._autoencoder.encode(x)
            reference = x if self.distance_to == "input" else self.decode(start)
        z = start.clone().requires_grad_(True)
        optimizer = OPTIMIZERS[self.optimizer]([z], lr=self.lr)
        largest_valid_logit = -math.log(self.target_confidence / (1 - self.target_confidence))

        n = len(x)
        best_cf, best_loss = torch.zeros_like(x), torch.full((n,), math.inf, device=x.device)
        best_iteration = torch.full((n,), -1, dtype=torch.long, device=x.device)
        best_logit, best_distance = torch.zeros(n, device=x.device), torch.zeros(n, device=x.device)
        for iteration in range(self.max_iter):
            cf = self.decode(z)
            loss, logit, distance = self.compute_loss(cf, reference)

            with torch.no_grad():  # keep the valid candidate with the lowest loss
                better = (logit <= largest_valid_logit) & (loss < best_loss)
                best_cf[better], best_loss[better], best_iteration[better] = cf[better], loss[better], iteration
                best_logit[better], best_distance[better] = logit[better], distance[better]

            optimizer.zero_grad()
            loss.sum().backward()
            optimizer.step()

        found = best_iteration >= 0
        last_logit, last_distance = logit.detach(), distance.detach()
        cfs = torch.where(found.view(-1, 1, 1, 1), best_cf, cf.detach())
        extras = [{
            "found": bool(found[i]),
            "iteration": int(best_iteration[i]) if found[i] else None,
            "logit": float(best_logit[i] if found[i] else last_logit[i]),
            "distance": float(best_distance[i] if found[i] else last_distance[i]),
        } for i in range(n)]
        return cfs, extras
