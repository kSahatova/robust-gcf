"""Run a CF method on an input set of a task and store the counterfactuals (see cf/store.py).

    ctx = load_task("celeba_smiling")
    generate_cfs(load_method("gcd"), ctx)

The method sees M0 in its own convention; validity is judged on the raw M0.
Progress is logged (logger `robust_gcf.cf.generate`) after the method is set up and after every batch,
and shown as a progress bar when the output is a terminal.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from robust_gcf.cf.base import CFMethod, load_method
from robust_gcf.cf.store import cf_dir, is_finished, load_cfs, save_cfs
from robust_gcf.core.schemas import CFRecord
from robust_gcf.core.task import TaskContext, pick_device
from robust_gcf.data.perturbations import is_clean, load_inputs
from robust_gcf.data.preprocessing import from_minus_one_one, to_minus_one_one

log = logging.getLogger(__name__)


def generate_cfs(method: CFMethod, ctx: TaskContext, inputs: str = "clean", seed: int = 0,
                 batch_size: int = 8, device=None, overwrite: bool = False,
                 max_images: Optional[int] = None, same_images_as: Optional[str] = None) -> Path:
    """Explain the images of `inputs` (the first `max_images`; default all) with `method`.
    Returns the output folder.

    same_images_as: name of another input set (e.g. "gaussian_0.01"); only the images with its
    eval_ids are explained, e.g. clean CFs for E1 on the images of the perturbed copies.

    Seeding: a stochastic method (`method.stochastic`) is run one image at a time, with torch
    seeded by `image_seed(seed, eval_id)` before each image, so an image's CF does not depend on
    the batch size, its position in the run, or the input set (clean or perturbed). Deterministic
    methods run in batches of `batch_size`.
    """
    if ctx.variant != "m0":
        raise ValueError(f"CFs are made with M0 only, got classifier variant {ctx.variant!r}")
    out_dir = cf_dir(ctx, method.name, inputs)
    if is_finished(out_dir) and not overwrite:
        raise FileExistsError(f"{out_dir} already holds finished CFs; pass overwrite=True to replace them")

    device = pick_device(device)
    evalset = load_inputs(ctx, inputs)  # the evaluation set or a perturbed copy of it
    selected = np.arange(len(evalset))
    if same_images_as is not None:
        selected = np.flatnonzero(np.isin(evalset.eval_ids, load_inputs(ctx, same_images_as).eval_ids))
    selected = selected[:max_images]
    n_images = len(selected)
    log.info(f"{method.name} on {ctx.name}/{inputs}: {n_images} of {len(evalset)} images"
             f"{f' (those of {same_images_as})' if same_images_as else ''}, batch size {batch_size}, device {device}")
    log.info(f"settings: {method.config()}")

    started_setup = time.perf_counter()
    method.setup(ctx, ctx.method_classifier(method.value_range, method.two_class, device), device)
    raw_classifier = ctx.classifier(device)
    log.info(f"method ready in {_duration(time.perf_counter() - started_setup)}")

    started_run = time.perf_counter()
    cf_batches, records = [], []
    # the bar shows on a terminal only; log messages are printed above it while it runs
    with logging_redirect_tqdm(), tqdm(total=n_images, desc=method.name, unit="image", disable=None) as progress:
        for start in range(0, n_images, batch_size):
            positions = selected[start:start + batch_size]
            factuals = evalset.tensor(positions).to(device)
            method_input = _method_input(method, ctx, evalset, positions).to(device)

            started = time.perf_counter()
            eval_ids = evalset.eval_ids[positions]
            method_output, extras = _run_seeded(method, method_input, eval_ids, seed)
            seconds_per_image = (time.perf_counter() - started) / len(positions)

            cfs = _to_evalset_format(method_output, method.value_range, factuals.shape[-1])
            p_factual = raw_classifier.predict_proba(factuals).tolist()
            p_cf = raw_classifier.predict_proba(cfs).tolist()
            for i in range(len(positions)):
                records.append(CFRecord(
                    method=method.name, dataset=ctx.dataset, target=ctx.name, inputs=inputs,
                    eval_id=int(eval_ids[i]), success=p_cf[i] < ctx.threshold,
                    p_factual=p_factual[i], p_cf=p_cf[i], runtime_s=seconds_per_image, extras=extras[i]))
            cf_batches.append(cfs.cpu().numpy())

            n_done, n_flipped = len(records), sum(record.success for record in records)
            seconds_left = (time.perf_counter() - started_run) / n_done * (n_images - n_done)
            log.info(f"images {start + 1}-{n_done} of {n_images}: {n_flipped}/{n_done} flipped so far, "
                     f"{_duration(seconds_per_image)} per image, about {_duration(seconds_left)} left")
            progress.set_postfix(flipped=f"{n_flipped}/{n_done}")
            progress.update(len(positions))

    save_cfs(out_dir, np.concatenate(cf_batches), records, config={
        "method": method.name, "method_config": method.config(), "dataset": ctx.dataset,
        "target": ctx.name, "inputs": inputs, "same_images_as": same_images_as,
        "threshold": ctx.threshold, "seed": seed,
        "seeding": "per image (seed * 1000003 + eval_id)" if method.stochastic else "none (deterministic)",
        "batch_size": batch_size})
    log.info(f"done in {_duration(time.perf_counter() - started_run)}: validity {n_flipped / n_images:.3f}, "
             f"saved to {out_dir}")
    return out_dir


def _duration(seconds: float) -> str:
    """Seconds as "42.0 s", "12.5 min" or "3.2 h"."""
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def _method_input(method: CFMethod, ctx: TaskContext, evalset, positions) -> torch.Tensor:
    """Factuals at the method's resolution and in its value range.

    Another resolution: clean factuals are read from that cache; perturbed ones exist only at
    the evaluation-set resolution and are resized (bilinear, antialias), noise included.
    """
    x = evalset.tensor(positions)
    if method.resolution not in (None, x.shape[-1]):
        if is_clean(evalset):
            x = evalset.tensor(positions, cache=ctx.cache(method.resolution))
        else:
            x = F.interpolate(x, size=(method.resolution, method.resolution), mode="bilinear",
                              align_corners=False, antialias=True)
    return to_minus_one_one(x) if method.value_range == "-11" else x


def image_seed(seed: int, eval_id: int) -> int:
    """torch seed for one image of a stochastic method: fixed by the run seed and the eval_id."""
    return seed * 1_000_003 + int(eval_id)


def _run_seeded(method: CFMethod, x: torch.Tensor, eval_ids, seed: int):
    """A batch at once (deterministic methods) or image by image, each seeded by its eval_id."""
    if not method.stochastic:
        return _run_batch(method, x)
    cfs, extras = [], []
    for i, eval_id in enumerate(eval_ids):
        torch.manual_seed(image_seed(seed, eval_id))
        cf, extra = _run_batch(method, x[i:i + 1])
        cfs.append(cf)
        extras.extend(extra)
    return torch.cat(cfs), extras


def _run_batch(method: CFMethod, x: torch.Tensor):
    """(counterfactuals, one extras dict per image), with the method's contract checked."""
    result = method.generate_batch(x)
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


RECONSTRUCTIONS, RECONSTRUCTIONS_INFO = "reconstructions.npy", "reconstructions.json"


def method_from_config(config: dict) -> CFMethod:
    """The method of a CF run, rebuilt with the settings in its config.json (keys that are not
    constructor arguments, e.g. a resolution set during setup, are dropped)."""
    import inspect
    method = load_method(config["method"])
    accepted = inspect.signature(type(method).__init__).parameters
    return load_method(config["method"], **{k: v for k, v in config["method_config"].items() if k in accepted})


def reconstruct_inputs(ctx: TaskContext, out_dir: Path, batch_size: int = 8, device=None,
                       overwrite: bool = False) -> Path:
    """Store the method's reconstructions (`CFMethod.reconstruct`, no edit) of the inputs of the
    finished CF run in `out_dir`: same method settings, images and per-image seeds as the CFs, in
    the evaluation-set format. Written next to the CFs as reconstructions.npy (rows in the order
    of meta.parquet) and reconstructions.json (eval_ids, method_config, seed). E1 uses them as the
    baseline sensitivity of the generative model alone."""
    out_dir = Path(out_dir)
    if (out_dir / RECONSTRUCTIONS_INFO).exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already holds reconstructions; pass overwrite=True to replace them")
    _, meta, config = load_cfs(out_dir)
    method = method_from_config(config)
    device = pick_device(device)
    method.setup(ctx, ctx.method_classifier(method.value_range, method.two_class, device), device)
    input_set = load_inputs(ctx, config["inputs"])
    position_of = {eval_id: i for i, eval_id in enumerate(input_set.eval_ids)}
    positions = np.array([position_of[e] for e in meta["eval_id"]])
    seed, batches = int(config["seed"]), []
    started = time.perf_counter()
    for start in range(0, len(positions), batch_size):
        chunk = positions[start:start + batch_size]
        x = _method_input(method, ctx, input_set, chunk).to(device)
        if method.stochastic:  # seeded per image as the CFs were
            outputs = []
            for i, eval_id in enumerate(input_set.eval_ids[chunk]):
                torch.manual_seed(image_seed(seed, eval_id))
                outputs.append(method.reconstruct(x[i:i + 1]))
            output = torch.cat(outputs)
        else:
            output = method.reconstruct(x)
        resolution = input_set.tensor(chunk[:1]).shape[-1]
        batches.append(_to_evalset_format(output.detach().float(), method.value_range, resolution).cpu().numpy())
        log.info(f"reconstructed {min(start + batch_size, len(positions))} of {len(positions)} images")
    (out_dir / RECONSTRUCTIONS_INFO).unlink(missing_ok=True)
    np.save(out_dir / RECONSTRUCTIONS, np.concatenate(batches))
    (out_dir / RECONSTRUCTIONS_INFO).write_text(json.dumps({
        "eval_ids": [int(e) for e in meta["eval_id"]], "method_config": config["method_config"],
        "seed": seed, "inputs": config["inputs"],
        "seconds_per_image": (time.perf_counter() - started) / len(positions)}, indent=2), encoding="utf-8")
    return out_dir
