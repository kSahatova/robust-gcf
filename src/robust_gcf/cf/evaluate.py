"""Evaluate stored CFs (any method) against their evaluation set and the raw M0.

For now: consistency checks, validity and pixel distances per image. The robustness metrics
(clean vs perturbed CFs, validity under other classifiers) are added here later.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch

from robust_gcf.cf.store import load_cfs
from robust_gcf.core.task import TaskContext, pick_device
from robust_gcf.data.evalset import load_evalset

PROBABILITY_TOLERANCE = 1e-2  # stored vs recomputed p_cf (CPU and GPU differ slightly)
UNCHANGED = 1 / 255  # a CF whose largest pixel change is below one gray level


def evaluate_cfs(out_dir: Path, ctx: TaskContext, device=None) -> Tuple[pd.DataFrame, List[str]]:
    """(one row per image, list of problems found; empty = the stored CFs are consistent).

    Distances are between CF and factual, per pixel value in [0, 1]. `p_cf` and `success` are
    recomputed from the stored images with the raw M0, not taken from meta.parquet.
    """
    cfs, meta, config = load_cfs(out_dir)
    evalset = load_evalset(ctx)
    factuals = evalset.tensor(np.arange(len(cfs))).numpy()

    problems = []
    if cfs.shape != factuals.shape:
        return pd.DataFrame(), [f"CFs have shape {cfs.shape}, the factuals {factuals.shape}"]
    if not np.isfinite(cfs).all():
        return pd.DataFrame(), ["CFs contain NaN or infinite values"]
    if cfs.min() < 0 or cfs.max() > 1:
        problems.append(f"CF values outside [0, 1]: {cfs.min():.3f} to {cfs.max():.3f}")
    if meta["eval_id"].tolist() != evalset.eval_ids[:len(cfs)].tolist():
        problems.append("eval_id order differs from the evaluation set")
    if config["threshold"] != ctx.threshold:
        problems.append(f"CFs were made with threshold {config['threshold']}, M0 has {ctx.threshold}")

    p_cf = _predict_proba(ctx.classifier(pick_device(device)), cfs)
    success = p_cf < ctx.threshold
    if np.abs(p_cf - meta["p_cf"]).max() > PROBABILITY_TOLERANCE:
        problems.append("stored p_cf differs from M0's output on the stored CFs")
    if (success != meta["success"]).any():
        problems.append(f"stored success flags differ for {(success != meta['success']).sum()} images")

    change = (cfs - factuals).reshape(len(cfs), -1)
    per_image = pd.DataFrame({
        "method": config["method"], "inputs": config["inputs"], "eval_id": meta["eval_id"],
        "p_factual": meta["p_factual"], "p_cf": p_cf, "success": success,
        "l1": np.abs(change).mean(1), "l2": np.sqrt((change ** 2).mean(1)), "linf": np.abs(change).max(1),
        "runtime_s": meta["runtime_s"]})
    return per_image, problems


def summarize(per_image: pd.DataFrame) -> dict:
    return {"n_images": len(per_image), "validity": per_image["success"].mean(),
            "n_unchanged": int((per_image["linf"] < UNCHANGED).sum()),
            **{f"mean_{c}": per_image[c].mean() for c in ("p_factual", "p_cf", "l1", "l2", "linf", "runtime_s")}}


@torch.no_grad()
def _predict_proba(classifier, images: np.ndarray, batch_size: int = 64) -> np.ndarray:
    device = next(classifier.parameters()).device
    batches = torch.from_numpy(images).split(batch_size)
    return torch.cat([classifier.predict_proba(b.to(device)).cpu() for b in batches]).numpy()
