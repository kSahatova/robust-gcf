"""E1 input perturbations: seeded Gaussian noise on the evaluation set, filtered by M0.

Noise:  x' = clip(x + sigma * z, 0, 1), z ~ N(0, 1) per pixel and channel, on the evaluation-set
        grid (128 px, what M0 sees). z comes from default_rng([seed, eval_id, draw]), so an image
        gets the same z whatever the batch, and the same z for every sigma: levels differ only
        in size, not in direction.
Filter: an image is kept only if M0 still predicts positive (p' >= t) and |p' - p| < 0.05
        (experimental setup, section 2).

Choosing the levels (decision log 2026-12-09): `sweep_sigma` records, per sigma, the share of
(image, draw) pairs passing the filter; `choose_sigma_max` takes the largest sigma, going up
from the smallest, at which at least 90% pass. E1 runs at sigma = 0.01 and sigma_max.

Layout: outputs/evalsets/{dataset}/{target}/
    sigma_sweep.csv                 one row per sigma (pass rate, |dp| statistics)
    perturbed/{name}/               name = "gaussian_{sigma}", also the CFs' `inputs` name
        manifest.parquet            EvalItem rows of the kept images, + p_perturbed
        images.npy                  float32 (N, C, R, R) in [0, 1]: not uint8, because
                                    sigma = 0.005 is about one gray level and rounding would change it
        perturbation.json           PerturbationSpec, written last (marks a complete copy)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch

from robust_gcf.core.paths import evalset_dir
from robust_gcf.core.schemas import PerturbationSpec
from robust_gcf.core.task import pick_device
from robust_gcf.data.evalset import EvalSet, load_evalset

SIGMAS = (0.005, 0.01, 0.02, 0.03, 0.05)
MAX_PROB_CHANGE = 0.05
MIN_PASS_RATE = 0.9
SWEEP_FILE = "sigma_sweep.csv"
MANIFEST, IMAGES, SPEC = "manifest.parquet", "images.npy", "perturbation.json"


def perturbed_name(sigma: float) -> str:
    """Folder and `inputs` name of a Gaussian copy, e.g. "gaussian_0.01"."""
    return f"gaussian_{sigma:g}"


def perturbed_dir(ctx, name: str) -> Path:
    return evalset_dir(ctx.outputs_root, ctx.dataset, ctx.name) / "perturbed" / name


def standard_noise(eval_ids: Sequence[int], shape, seed: int, draw: int = 0) -> np.ndarray:
    """z ~ N(0, 1) of shape (len(eval_ids), *shape), one seeded field per image."""
    return np.stack([np.random.default_rng([seed, int(i), draw]).standard_normal(shape, dtype=np.float32)
                     for i in eval_ids])


def add_gaussian_noise(x: np.ndarray, eval_ids: Sequence[int], sigma: float, seed: int,
                       draw: int = 0) -> np.ndarray:
    """x' = clip(x + sigma * z, 0, 1) for float images x (N, C, R, R) in [0, 1]."""
    z = standard_noise(eval_ids, x.shape[1:], seed, draw)
    return np.clip(x + sigma * z, 0.0, 1.0).astype(np.float32)


def passes_filter(p_clean: np.ndarray, p_perturbed: np.ndarray, threshold: float,
                  max_prob_change: float = MAX_PROB_CHANGE) -> np.ndarray:
    """M0's prediction unchanged and |p' - p| < max_prob_change (every factual is predicted positive)."""
    same_prediction = (p_perturbed >= threshold) == (p_clean >= threshold)
    return same_prediction & (np.abs(p_perturbed - p_clean) < max_prob_change)


@torch.no_grad()
def predict_proba(classifier, images: np.ndarray, batch_size: int = 64) -> np.ndarray:
    device = next(classifier.parameters()).device
    batches = torch.from_numpy(images).split(batch_size)
    return torch.cat([classifier.predict_proba(b.to(device)).cpu() for b in batches]).numpy()


def sweep_sigma(ctx, sigmas: Sequence[float] = SIGMAS, seed: int = 0, n_draws: int = 10,
                device=None) -> pd.DataFrame:
    """Share of (image, draw) pairs passing the filter, per sigma, on the evaluation set.

    Several draws per image make the share less noisy with 50 images; draw 0 is the one
    `build_perturbed_set` stores.
    """
    evalset = load_evalset(ctx)
    classifier = ctx.classifier(pick_device(device))
    x = evalset.tensor().numpy()
    p_clean = predict_proba(classifier, x)
    rows = []
    for sigma in sigmas:
        passed, changes = [], []
        for draw in range(n_draws):
            p = predict_proba(classifier, add_gaussian_noise(x, evalset.eval_ids, sigma, seed, draw))
            passed.append(passes_filter(p_clean, p, ctx.threshold))
            changes.append(np.abs(p - p_clean))
        passed, changes = np.concatenate(passed), np.concatenate(changes)
        rows.append({"sigma": sigma, "n_images": len(evalset), "n_draws": n_draws, "n_pass": int(passed.sum()),
                     "pass_rate": passed.mean(), "mean_abs_dp": changes.mean(),
                     "p95_abs_dp": np.quantile(changes, 0.95), "max_abs_dp": changes.max()})
    return pd.DataFrame(rows)


def choose_sigma_max(sweep: pd.DataFrame, min_pass_rate: float = MIN_PASS_RATE) -> Optional[float]:
    """Largest sigma, going up from the smallest, before the pass rate first drops below
    `min_pass_rate`; None if even the smallest sigma fails."""
    sigma_max = None
    for row in sweep.sort_values("sigma").itertuples():
        if row.pass_rate < min_pass_rate:
            break
        sigma_max = float(row.sigma)
    return sigma_max


def build_perturbed_set(ctx, sigma: float, seed: int = 0, device=None, overwrite: bool = False) -> Path:
    """Store the Gaussian copy of the evaluation set at `sigma` (draw 0), kept images only."""
    out = perturbed_dir(ctx, perturbed_name(sigma))
    if (out / SPEC).exists() and not overwrite:
        raise FileExistsError(f"{out} already holds a perturbed set; pass overwrite=True to replace it")
    evalset = load_evalset(ctx)
    classifier = ctx.classifier(pick_device(device))
    x = evalset.tensor().numpy()
    x_perturbed = add_gaussian_noise(x, evalset.eval_ids, sigma, seed)
    p_perturbed = predict_proba(classifier, x_perturbed)
    keep = passes_filter(predict_proba(classifier, x), p_perturbed, ctx.threshold)

    manifest = evalset.items.loc[keep].reset_index(drop=True)
    manifest = manifest.assign(perturbation_id=1, perturbation="gaussian", perturbation_param=sigma,
                               perturbation_seed=seed, p_perturbed=p_perturbed[keep])
    out.mkdir(parents=True, exist_ok=True)
    (out / SPEC).unlink(missing_ok=True)  # incomplete until the spec is rewritten
    manifest.to_parquet(out / MANIFEST, index=False)
    np.save(out / IMAGES, x_perturbed[keep])
    PerturbationSpec(dataset=ctx.dataset, target=ctx.name, name=perturbed_name(sigma), sigma=sigma,
                     seed=seed, max_prob_change=MAX_PROB_CHANGE, classifier_threshold=ctx.threshold,
                     n_evalset=len(evalset), n_kept=int(keep.sum())).save(out / SPEC)
    return out


class PerturbedSet:
    """A stored perturbed copy, read like an EvalSet: `len()`, `.items`, `.spec`, `.images`
    (float32 NCHW), `.eval_ids`, `.tensor(positions)`."""

    def __init__(self, path):
        self.path = Path(path)
        if not (self.path / SPEC).exists():
            raise FileNotFoundError(f"no complete perturbed set at {self.path} (missing {SPEC}); "
                                    f"run scripts/build_perturbations.py")
        self.spec = PerturbationSpec.load(self.path / SPEC)
        self.items = pd.read_parquet(self.path / MANIFEST)
        self.images = np.load(self.path / IMAGES)
        if len(self.items) != len(self.images) or len(self.items) != self.spec.n_kept:
            raise ValueError(f"perturbed set at {self.path} is inconsistent")

    def __len__(self) -> int:
        return len(self.items)

    @property
    def eval_ids(self) -> np.ndarray:
        return self.items["eval_id"].to_numpy()

    def tensor(self, positions: Optional[Sequence[int]] = None) -> torch.Tensor:
        """Perturbed images as float32 (B, C, R, R) in [0, 1]."""
        pos = np.arange(len(self)) if positions is None else np.asarray(positions)
        return torch.from_numpy(self.images[pos].copy())


def load_inputs(ctx, inputs: str = "clean"):
    """The input set a CF method explains: the evaluation set ("clean") or a perturbed copy."""
    return load_evalset(ctx) if inputs == "clean" else PerturbedSet(perturbed_dir(ctx, inputs))


def is_clean(input_set) -> bool:
    return isinstance(input_set, EvalSet)
