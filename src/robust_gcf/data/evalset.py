"""The evaluation set: the fixed factual instances every CF method explains.

Rule (experimental setup, section 2; decision log 2026-11-24 and 2026-11-29):
    test split, label 1 (correctly labeled positive), predicted positive by M0 (p >= t) with
    centered confidence sigmoid(z - log(t / (1 - t))) >= 0.7, then 100 drawn at random (seeded).
Confidence is measured relative to the stored threshold, so every task gets the same margin
above its decision boundary (celeba_young, t = 0.834: raw p >= 0.922; t = 0.5 tasks: p >= 0.7).

Layout: outputs/evalsets/{dataset}/{target}/
    manifest.parquet   EvalItem rows (eval_id, cache_index, image_id, label, p_m0, ...)
    images.npy         uint8 (N, R, R, C), the factuals at the M0 cache resolution
    evalset.json       EvalSetSpec, written last (marks a complete set)

Fixed once: `build_evalset` refuses to overwrite an existing set unless asked to.
`reduce_evalset` shrinks a stored set to a seeded random subset of it (100 -> 50 for E1, decision
log 2026-12-09); the full set is kept in full_n{N}/ next to it. eval_ids keep their values.
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from robust_gcf.core.paths import evalset_dir
from robust_gcf.core.schemas import EvalItem, EvalSetSpec
from robust_gcf.data.datasets import CachedImageDataset, target_frame
from robust_gcf.data.preprocessing import to_float_chw

MANIFEST, IMAGES, SPEC = "manifest.parquet", "images.npy", "evalset.json"


def centered_confidence(logits: np.ndarray, threshold: float) -> np.ndarray:
    """sigmoid(z - log(t / (1 - t))): probability measured relative to the threshold."""
    z = np.asarray(logits, dtype=np.float64) - math.log(threshold / (1.0 - threshold))
    return 1.0 / (1.0 + np.exp(-z))


def select_evalset(frame: pd.DataFrame, logits: np.ndarray, threshold: float, n: int,
                   min_confidence: float, seed: int):
    """(selected rows, number of candidates): rows of `frame` (cache_index, image_id, label)
    passing the rule, `n` of them drawn with `seed`, sorted by cache_index.

    Pure numpy/pandas, so the rule can be tested without a model.
    """
    logits = np.asarray(logits, dtype=np.float64)
    p = 1.0 / (1.0 + np.exp(-logits))
    conf = centered_confidence(logits, threshold)
    ok = (frame["label"].to_numpy() == 1) & (p >= threshold) & (conf >= min_confidence)
    cand = frame.loc[ok].assign(p_m0=p[ok], conf_centered=conf[ok])
    if len(cand) < n:
        raise ValueError(f"only {len(cand)} images pass the rule, {n} requested")
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(cand), size=n, replace=False))
    out = cand.iloc[pick].sort_values("cache_index").reset_index(drop=True)
    out.insert(0, "eval_id", np.arange(n, dtype=np.int64))
    return out, len(cand)


@torch.no_grad()
def _score(model, cache, cache_indices, batch_size: int, num_workers: int, device) -> np.ndarray:
    ds = CachedImageDataset(cache, cache_indices)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda")
    return torch.cat([model(b["image"].to(device)).float().cpu() for b in loader]).numpy()


def score_positives(ctx, split: str, batch_size: int = 256, num_workers: int = 4,
                    device=None) -> Tuple[pd.DataFrame, np.ndarray]:
    """(rows, logits) of the label-1 images of a split: the candidates for `select_evalset`."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cache = ctx.cache()
    f = target_frame(cache, ctx.target)
    f = f.loc[(f["split"] == split) & (f["label"] == 1)].reset_index(drop=True)
    logits = _score(ctx.classifier(device), cache, f["cache_index"].to_numpy(), batch_size, num_workers, device)
    return f, logits


def build_evalset(ctx, n: int = 100, min_confidence: float = 0.7, seed: int = 0,
                  split: str = "test", batch_size: int = 256, num_workers: int = 4,
                  device=None, overwrite: bool = False) -> Path:
    """Select and store the evaluation set of `ctx` (a core.task.TaskContext)."""
    out = evalset_dir(ctx.outputs_root, ctx.dataset, ctx.name)
    if (out / SPEC).exists() and not overwrite:
        raise FileExistsError(f"{out} already holds an evaluation set; it is fixed once "
                              f"(pass overwrite=True only before any CF has been generated)")
    cache = ctx.cache()
    f, logits = score_positives(ctx, split, batch_size, num_workers, device)
    sel, n_cand = select_evalset(f, logits, ctx.threshold, n, min_confidence, seed)

    rows = [EvalItem(eval_id=int(r.eval_id), cache_index=int(r.cache_index), image_id=str(r.image_id),
                     label=int(r.label), p_m0=float(r.p_m0)).to_dict() for r in sel.itertuples()]
    out.mkdir(parents=True, exist_ok=True)
    (out / SPEC).unlink(missing_ok=True)  # incomplete until the spec is rewritten
    manifest = pd.DataFrame(rows)
    manifest["conf_centered"] = sel["conf_centered"].to_numpy()
    manifest.to_parquet(out / MANIFEST, index=False)
    np.save(out / IMAGES, np.ascontiguousarray(cache.images[sel["cache_index"].to_numpy()]))
    EvalSetSpec(dataset=ctx.dataset, target=ctx.name, split=split, n=n, min_confidence=min_confidence,
                seed=seed, classifier_variant=ctx.variant, classifier_threshold=ctx.threshold,
                n_positive=len(f), n_candidates=n_cand, cache_resolution=cache.manifest.resolution,
                crop=cache.manifest.crop).save(out / SPEC)
    return out


def reduce_evalset(ctx, n: int) -> Path:
    """Keep `n` images of the stored evaluation set, drawn at random with the set's own seed.
    The full set is copied to full_n{N}/ first. A uniform draw from a uniform
    draw is again a uniform draw from the candidates, so the selection rule is unchanged.
    """
    full = load_evalset(ctx)
    if full.spec.reduced_from is not None:
        raise ValueError(f"{full.path} was already reduced from {full.spec.reduced_from} images")
    if n >= len(full):
        raise ValueError(f"the evaluation set has {len(full)} images, cannot reduce it to {n}")
    backup = full.path / f"full_n{len(full)}"
    backup.mkdir(exist_ok=True)
    for name in (MANIFEST, IMAGES, SPEC):
        shutil.copy2(full.path / name, backup / name)

    pick = np.sort(np.random.default_rng(full.spec.seed).choice(len(full), size=n, replace=False))
    (full.path / SPEC).unlink()  # incomplete until the spec is rewritten
    full.items.iloc[pick].reset_index(drop=True).to_parquet(full.path / MANIFEST, index=False)
    np.save(full.path / IMAGES, np.ascontiguousarray(full.images[pick]))
    full.spec.replace(n=n, reduced_from=len(full)).save(full.path / SPEC)
    return full.path


class EvalSet:
    """A stored evaluation set. `len()`, `.items` (DataFrame), `.spec`, `.images` (uint8 NHWC)."""

    def __init__(self, path):
        self.path = Path(path)
        if not (self.path / SPEC).exists():
            raise FileNotFoundError(f"no complete evaluation set at {self.path} (missing {SPEC}); "
                                    f"run scripts/build_evalset.py")
        self.spec = EvalSetSpec.load(self.path / SPEC)
        self.items = pd.read_parquet(self.path / MANIFEST)
        self.images = np.load(self.path / IMAGES)
        if len(self.items) != len(self.images) or len(self.items) != self.spec.n:
            raise ValueError(f"evaluation set at {self.path} is inconsistent")

    def __len__(self) -> int:
        return len(self.items)

    @property
    def eval_ids(self) -> np.ndarray:
        return self.items["eval_id"].to_numpy()

    def tensor(self, positions: Optional[Sequence[int]] = None, cache=None) -> torch.Tensor:
        """Factuals as float32 (B, C, R, R) in [0, 1].

        cache: an ImageCache at another resolution (e.g. `ctx.cache(256)` for GCD); the same
        images are then read from it by cache_index. Default: the stored M0-resolution images.
        """
        pos = np.arange(len(self)) if positions is None else np.asarray(positions)
        if cache is None:
            arr = self.images[pos]
        else:
            if cache.manifest.crop != self.spec.crop:
                raise ValueError(f"cache crop {cache.manifest.crop!r} != evaluation set crop {self.spec.crop!r}")
            arr = cache.images[self.items["cache_index"].to_numpy()[pos]]
        return torch.stack([to_float_chw(a) for a in arr])


def load_evalset(ctx=None, outputs_root="outputs", dataset: Optional[str] = None,
                 target: Optional[str] = None) -> EvalSet:
    """Load by task context, or by (outputs_root, dataset, target)."""
    if ctx is not None:
        outputs_root, dataset, target = ctx.outputs_root, ctx.dataset, ctx.name
    return EvalSet(evalset_dir(outputs_root, dataset, target))
