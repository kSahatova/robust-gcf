"""E2, model robustness: do CFs made with M0 stay valid under other classifiers?

The CFs are never regenerated: each variant (e.g. seed_1, subsample0.8_seed1) judges the stored
M0 CFs with its own decision threshold, on the raw probability, as M0 does for validity.

Per image and variant:
    m0_valid             M0 calls the CF negative (p_cf < M0's threshold): a valid CF to begin with
    factual_positive     the variant still calls the factual positive; if not, the CF explains a
                         prediction the variant does not make, and the image is left out
    valid                the variant calls the CF negative
    invalidated          m0_valid, factual_positive and not valid
Per method, input set and variant (`summarize_variants`), over the images that are m0_valid and
factual_positive:
    validity             share of CFs the variant also calls negative
    invalidation_rate    1 - validity
Per kind of change (`summarize_changes`): mean, std, min and max of these over the instances
(e.g. the 5 seeds).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from robust_gcf.cf.store import load_cfs
from robust_gcf.core.task import TaskContext, load_task, pick_device
from robust_gcf.data.perturbations import load_inputs, predict_proba
from robust_gcf.models.checkpoint import MODEL_FILE


def find_variants(ctx: TaskContext) -> List[str]:
    """Names of the task's classifiers other than M0 that hold a saved model, sorted."""
    folder = Path(ctx.outputs_root) / "classifiers" / ctx.dataset / ctx.name
    return sorted(d.name for d in folder.iterdir() if d.name != "m0" and (d / MODEL_FILE).exists())


def change_kind(variant: str) -> str:
    """The kind of model change a variant belongs to: "seed_3" -> "seed",
    "subsample0.8_seed1" -> "subsample0.8"."""
    match = re.fullmatch(r"(.*?)_?seed_?\d+", variant)
    return (match.group(1) or "seed") if match else variant


def evaluate_under_variant(out_dir: Path, ctx: TaskContext, variant: str, device=None) -> pd.DataFrame:
    """One row per CF of the run in `out_dir` (made with M0 of `ctx`), judged by `variant`."""
    cfs, meta, config = load_cfs(out_dir)
    input_set = load_inputs(ctx, config["inputs"])
    position_of = {eval_id: i for i, eval_id in enumerate(input_set.eval_ids)}
    factuals = input_set.tensor([position_of[i] for i in meta["eval_id"]]).numpy()

    device = pick_device(device)
    other = load_task(ctx.name, ctx.outputs_root, ctx.data_root, variant=variant)
    p_cf_m0 = predict_proba(ctx.classifier(device).eval(), cfs)
    variant_classifier = other.classifier(device).eval()
    p_factual, p_cf = predict_proba(variant_classifier, factuals), predict_proba(variant_classifier, cfs)

    m0_valid = p_cf_m0 < ctx.threshold
    factual_positive = p_factual >= other.threshold
    valid = p_cf < other.threshold
    return pd.DataFrame({
        "method": config["method"], "inputs": config["inputs"], "variant": variant,
        "change": change_kind(variant), "eval_id": meta["eval_id"].to_numpy(),
        "threshold": other.threshold, "p_cf_m0": p_cf_m0, "m0_valid": m0_valid,
        "p_factual": p_factual, "factual_positive": factual_positive,
        "p_cf": p_cf, "valid": valid, "invalidated": m0_valid & factual_positive & ~valid})


def summarize_variants(per_image: pd.DataFrame) -> pd.DataFrame:
    """One row per method, input set and variant."""
    rows = []
    for (method, inputs, variant), group in per_image.groupby(["method", "inputs", "variant"], sort=True):
        judged = group[group["m0_valid"] & group["factual_positive"]]
        validity = judged["valid"].mean() if len(judged) else np.nan
        rows.append({
            "method": method, "inputs": inputs, "variant": variant, "change": group["change"].iloc[0],
            "n_images": len(group), "n_m0_valid": int(group["m0_valid"].sum()),
            "n_factual_negative": int((~group["factual_positive"]).sum()),
            "n_judged": len(judged), "validity": validity, "invalidation_rate": 1 - validity,
            "mean_p_cf": judged["p_cf"].mean() if len(judged) else np.nan})
    return pd.DataFrame(rows)


def summarize_changes(by_variant: pd.DataFrame) -> pd.DataFrame:
    """One row per method, input set and kind of change: statistics over its instances."""
    stats = by_variant.groupby(["method", "inputs", "change"])["validity"].agg(
        ["count", "mean", "std", "min", "max"])
    stats.columns = ["n_instances", "validity_mean", "validity_std", "validity_min", "validity_max"]
    stats["invalidation_rate_mean"] = 1 - stats["validity_mean"]
    return stats.reset_index()
