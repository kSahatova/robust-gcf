"""Run a CF method on a task's evaluation set and store the counterfactuals.

    ctx = load_task("celeba_smiling")
    generate_cfs(MyMethod(), ctx, run_seed=0)

Output: outputs/cfs/{method}/{dataset}/{target}/{variant}/seed{k}/
    cfs.npy        float32 (N, C, R, R) in [0, 1], in evaluation-set order and resolution
    meta.parquet   one CFRecord per image (`extras` stored as a JSON string)
    run.json       settings and validity of the run, written last (marks a complete run)
A trial run on the first n images (`max_images=n`) goes to seed{k}_first{n}/ instead.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from robust_gcf.cf.base import CFMethod
from robust_gcf.core.paths import cfs_dir
from robust_gcf.core.schemas import CFRecord
from robust_gcf.core.task import TaskContext, pick_device
from robust_gcf.data.evalset import EvalSet, load_evalset
from robust_gcf.data.preprocessing import from_minus_one_one, to_minus_one_one

CFS, META, RUN = "cfs.npy", "meta.parquet", "run.json"


def generate_cfs(method: CFMethod, ctx: TaskContext, run_seed: int = 0, batch_size: int = 8,
                 device=None, overwrite: bool = False, max_images: Optional[int] = None) -> Path:
    """Explain the evaluation-set images with `method` (the first `max_images`; default all).
    Returns the output folder."""
    out_dir = run_dir(ctx, method.name, run_seed, max_images)
    if (out_dir / RUN).exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already holds a complete run; pass overwrite=True to replace it")

    device = pick_device(device)
    evalset = load_evalset(ctx)
    method.setup(ctx, ctx.method_classifier(method.value_range, method.two_class, device), device)
    raw_classifier = ctx.classifier(device)

    n_images = len(evalset) if max_images is None else min(max_images, len(evalset))

    cf_batches, records = [], []
    for start in range(0, n_images, batch_size):
        positions = np.arange(start, min(start + batch_size, n_images))
        factuals = evalset.tensor(positions).to(device)
        method_input = _method_input(method, ctx, evalset, positions).to(device)
        seed = _batch_seed(run_seed, evalset.eval_ids[start])

        started = time.perf_counter()
        torch.manual_seed(seed)
        method_output, extras = _run_batch(method, method_input, seed)
        seconds_per_image = (time.perf_counter() - started) / len(positions)

        cfs = _to_evalset_format(method_output, method.value_range, factuals.shape[-1])
        p_factual = raw_classifier.predict_proba(factuals).tolist()
        p_cf = raw_classifier.predict_proba(cfs).tolist()
        for i, position in enumerate(positions):
            records.append(CFRecord(
                method=method.name, dataset=ctx.dataset, target=ctx.name,
                eval_id=int(evalset.eval_ids[position]), classifier_variant=ctx.variant,
                run_seed=run_seed, success=p_cf[i] < ctx.threshold, p_factual=p_factual[i],
                p_cf=p_cf[i], runtime_s=seconds_per_image, extras=extras[i]))
        cf_batches.append(cfs.cpu().numpy())

    _save_run(out_dir, np.concatenate(cf_batches), records, settings={
        "method": method.name, "method_config": method.config(), "dataset": ctx.dataset,
        "target": ctx.name, "classifier_variant": ctx.variant, "threshold": ctx.threshold,
        "run_seed": run_seed, "batch_size": batch_size})
    return out_dir


def run_dir(ctx: TaskContext, method_name: str, run_seed: int = 0,
            max_images: Optional[int] = None) -> Path:
    run_name = f"seed{run_seed}" + (f"_first{max_images}" if max_images is not None else "")
    return cfs_dir(ctx.outputs_root, method_name, ctx.dataset, ctx.name) / ctx.variant / run_name


def load_run(out_dir: Path):
    """(cfs, meta, run) as stored by `generate_cfs`: array, DataFrame, dict."""
    if not (out_dir / RUN).exists():
        raise FileNotFoundError(f"no complete run at {out_dir} (missing {RUN})")
    run = json.loads((out_dir / RUN).read_text(encoding="utf-8"))
    return np.load(out_dir / CFS), pd.read_parquet(out_dir / META), run


def _batch_seed(run_seed: int, first_eval_id: int) -> int:
    """Reproducible for a fixed batch size (recorded in run.json)."""
    return run_seed * 1_000_003 + int(first_eval_id)


def _method_input(method: CFMethod, ctx: TaskContext, evalset: EvalSet, positions) -> torch.Tensor:
    """Factuals at the method's resolution and in its value range."""
    needs_other_resolution = method.resolution not in (None, evalset.spec.cache_resolution)
    cache = ctx.cache(method.resolution) if needs_other_resolution else None
    x = evalset.tensor(positions, cache=cache)
    return to_minus_one_one(x) if method.value_range == "-11" else x


def _run_batch(method: CFMethod, x: torch.Tensor, seed: int):
    """(counterfactuals, one extras dict per image), with the method's contract checked."""
    result = method.generate_batch(x, seed)
    cfs, extras = result if isinstance(result, tuple) else (result, [{} for _ in x])
    if cfs.shape != x.shape or len(extras) != len(x):
        raise ValueError(f"{method.name}: expected {len(x)} CFs of shape {tuple(x.shape[1:])}, got "
                         f"{tuple(cfs.shape)} with {len(extras)} extras")
    return cfs.detach().float(), extras


def _to_evalset_format(cfs: torch.Tensor, value_range: str, resolution: int) -> torch.Tensor:
    """Back to [0, 1] and the evaluation-set resolution, so all methods share one pixel grid."""
    if value_range == "-11":
        cfs = from_minus_one_one(cfs)
    if cfs.shape[-1] != resolution:
        cfs = F.interpolate(cfs, size=(resolution, resolution), mode="bilinear",
                            align_corners=False, antialias=True)
    return cfs.clamp(0, 1)


def _save_run(out_dir: Path, cfs: np.ndarray, records, settings: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / RUN).unlink(missing_ok=True)  # incomplete until run.json is rewritten
    np.save(out_dir / CFS, cfs)

    rows = [record.to_dict() for record in records]
    for row in rows:
        row["extras"] = json.dumps(row["extras"])  # parquet cannot store empty dicts
    pd.DataFrame(rows).to_parquet(out_dir / META, index=False)

    validity = float(np.mean([record.success for record in records]))
    run = {**settings, "n_images": len(records), "validity": validity}
    (out_dir / RUN).write_text(json.dumps(run, indent=2), encoding="utf-8")
