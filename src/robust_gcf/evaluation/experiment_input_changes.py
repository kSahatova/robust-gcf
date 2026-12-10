"""E1, input robustness: compare the CF of each clean image x with the CF of its perturbed copy x'.

Pairs are matched by eval_id: the clean CF run (made with --same-images-as) and the perturbed run
must both hold the image. Notation: x_cf, x'_cf the two CFs; delta = x_cf - x and delta' = x'_cf - x'
the two change maps. Pixel values are in [0, 1]; images (N, C, R, R) float32.

1. How far apart are the two CFs?
    cf_l1, cf_l2         mean |x_cf - x'_cf| and its root mean square
    cf_lpips             LPIPS (AlexNet, the package's recommended metric network; GCD optimises
                         with VGG, so the metric is not the one GCD was selected on)
    cf_ssim              SSIM(x_cf, x'_cf) (structure based; more meaningful than LPIPS on X-rays)
    sensitivity_l1/_l2   cf distance / input distance d(x, x'): above 1 the method amplifies the
                         input change
    sensitivity_rec_l1   the same for the method's reconstructions with no edit,
                         d(rec(x), rec(x')) / d(x, x') (scripts/reconstruct_inputs.py): what the
                         generative model alone does to the noise. A VAE projects noisy inputs
                         back onto smooth images, so a CF sensitivity below 1 may be inherited
                         from it rather than earned by the explanation.
    edit_amplification   sensitivity_l1 / sensitivity_rec_l1 = d(cf, cf') / d(rec, rec'): about 1
                         when the CF is as stable as the reconstruction it is built from; clearly
                         above 1 when the editing step adds instability (E1's main question)
2. Do the two CFs make the same change? (the main group)
    delta_cosine         cos(delta, delta') over all pixels and channels
    edit_iou             soft IoU of the whole change maps, sum min(|delta|, |delta'|) /
                         sum max(|delta|, |delta'|) over all pixels (per pixel: mean over
                         channels); 1 only when the two edits have the same size everywhere
    edit_size_diff       | rms(delta) - rms(delta') |, with edit_l2 and edit_l2_perturbed
    edit_l1              proximity of the clean CF, L1(x, x_cf) = mean |delta|
3. Is the outcome the same?
    valid, valid_perturbed   M0 calls the CF negative (centered p < 0.5, i.e. raw p < threshold)
    same_validity
    confidence_diff      | p(x_cf) - p(x'_cf) |, centered p in fp32 as everywhere in E1
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from robust_gcf.cf.generate import RECONSTRUCTIONS, RECONSTRUCTIONS_INFO
from robust_gcf.cf.store import cf_dir, load_cfs
from robust_gcf.core.task import TaskContext, pick_device
from robust_gcf.data.perturbations import centered_classifier, load_inputs, predict_proba

# ---- metrics on batches of images (N, C, R, R), one value per image

def mean_abs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(a - b).reshape(len(a), -1).mean(1)


def rms(a: np.ndarray) -> np.ndarray:
    return np.sqrt((a.reshape(len(a), -1) ** 2).mean(1))


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """cos(a_i, b_i) over all values; NaN where either map is all zero."""
    a, b = a.reshape(len(a), -1).astype(np.float64), b.reshape(len(b), -1).astype(np.float64)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norms > 0, (a * b).sum(1) / norms, np.nan)


def edit_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Soft IoU of |a| and |b| (channel mean) over all pixels, per image:
    sum min(|a|, |b|) / sum max(|a|, |b|); NaN where both maps are all zero."""
    a = np.abs(a).mean(1).reshape(len(a), -1).astype(np.float64)
    b = np.abs(b).mean(1).reshape(len(b), -1).astype(np.float64)
    union = np.maximum(a, b).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, np.minimum(a, b).sum(1) / union, np.nan)


def ssim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from skimage.metrics import structural_similarity
    return np.array([structural_similarity(x.transpose(1, 2, 0), y.transpose(1, 2, 0), channel_axis=2,
                                           data_range=1.0) for x, y in zip(a, b)])


_LPIPS: Dict[str, torch.nn.Module] = {}


@torch.no_grad()
def lpips_distance(a: np.ndarray, b: np.ndarray, device=None, batch_size: int = 32) -> np.ndarray:
    import lpips
    device = pick_device(device)
    if str(device) not in _LPIPS:
        _LPIPS[str(device)] = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    net = _LPIPS[str(device)]

    def prepare(x):  # [0, 1] -> [-1, 1], grayscale -> 3 channels
        x = torch.from_numpy(x).to(device) * 2 - 1
        return x.expand(-1, 3, -1, -1) if x.shape[1] == 1 else x
    return torch.cat([net(prepare(a[i:i + batch_size]), prepare(b[i:i + batch_size])).flatten().cpu()
                      for i in range(0, len(a), batch_size)]).numpy()


# ---- pairing and evaluation

def load_reconstructions(folder: Path, eval_ids, method_config: dict) -> Optional[np.ndarray]:
    """The stored reconstructions of a CF run for `eval_ids`, or None if there are none, or if
    they were made with other method settings than the CFs."""
    info_path = Path(folder) / RECONSTRUCTIONS_INFO
    if not info_path.exists():
        return None
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info["method_config"] != method_config:
        return None
    position = {e: i for i, e in enumerate(info["eval_ids"])}
    if any(int(e) not in position for e in eval_ids):
        return None
    return np.load(Path(folder) / RECONSTRUCTIONS)[[position[int(e)] for e in eval_ids]]


def load_pairs(ctx: TaskContext, method: str, inputs: str) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """The images of the perturbed CF run `inputs` that the clean run also holds, in the
    perturbed run's order: (eval_ids frame, {x, x_p, cf, cf_p, rec, rec_p}); rec and rec_p are
    None unless both runs have reconstructions made with their settings."""
    cf_clean, meta_clean, config_clean = load_cfs(cf_dir(ctx, method, "clean"))
    cf_pert, meta_pert, config = load_cfs(cf_dir(ctx, method, inputs))
    if config["inputs"] != inputs:
        raise ValueError(f"{cf_dir(ctx, method, inputs)} holds CFs of {config['inputs']!r}")
    for key in ("method_config", "seed"):  # otherwise the pair differs by more than the noise
        if config_clean.get(key) != config.get(key):
            raise ValueError(f"{method}: the clean and {inputs} CFs were made with different {key}: "
                             f"{config_clean.get(key)} vs {config.get(key)}; regenerate one of them")
    clean_position = {e: i for i, e in enumerate(meta_clean["eval_id"])}
    keep = [i for i, e in enumerate(meta_pert["eval_id"]) if e in clean_position]
    eval_ids = meta_pert["eval_id"].to_numpy()[keep]

    evalset, perturbed = load_inputs(ctx, "clean"), load_inputs(ctx, inputs)
    evalset_position = {e: i for i, e in enumerate(evalset.eval_ids)}
    perturbed_position = {e: i for i, e in enumerate(perturbed.eval_ids)}
    images = {
        "x": evalset.tensor([evalset_position[e] for e in eval_ids]).numpy(),
        "x_p": perturbed.tensor([perturbed_position[e] for e in eval_ids]).numpy(),
        "cf": cf_clean[[clean_position[e] for e in eval_ids]],
        "cf_p": cf_pert[keep],
        "rec": load_reconstructions(cf_dir(ctx, method, "clean"), eval_ids, config_clean["method_config"]),
        "rec_p": load_reconstructions(cf_dir(ctx, method, inputs), eval_ids, config["method_config"])}
    if images["rec"] is None or images["rec_p"] is None:
        images["rec"] = images["rec_p"] = None
    frame = pd.DataFrame({"eval_id": eval_ids})
    frame.attrs.update(n_unpaired=len(meta_pert) - len(keep), sigma=perturbed.spec.sigma)
    return frame, images


def evaluate_pairs(ctx: TaskContext, method: str, inputs: str, device=None) -> pd.DataFrame:
    """One row per image of the perturbed run `inputs`, paired with its clean CF."""
    frame, im = load_pairs(ctx, method, inputs)
    if len(frame) == 0:
        return frame
    x, x_p, cf, cf_p = im["x"], im["x_p"], im["cf"], im["cf_p"]
    delta, delta_p = cf - x, cf_p - x_p

    classifier = centered_classifier(ctx, device)
    p_cf, p_cf_p = predict_proba(classifier, cf), predict_proba(classifier, cf_p)
    input_l1, input_l2 = mean_abs(x, x_p), rms(x - x_p)
    cf_l1, cf_l2 = mean_abs(cf, cf_p), rms(cf - cf_p)
    edit_l2, edit_l2_p = rms(delta), rms(delta_p)
    with np.errstate(invalid="ignore", divide="ignore"):
        sensitivity_l1, sensitivity_l2 = cf_l1 / input_l1, cf_l2 / input_l2
        if im["rec"] is not None:
            rec_l1 = mean_abs(im["rec"], im["rec_p"])
            sensitivity_rec_l1, edit_amplification = rec_l1 / input_l1, cf_l1 / rec_l1
        else:
            rec_l1 = sensitivity_rec_l1 = edit_amplification = np.full(len(frame), np.nan)
    return frame.assign(
        method=method, inputs=inputs, sigma=frame.attrs["sigma"],
        input_l1=input_l1, input_l2=input_l2,
        cf_l1=cf_l1, cf_l2=cf_l2, cf_lpips=lpips_distance(cf, cf_p, device), cf_ssim=ssim(cf, cf_p),
        sensitivity_l1=sensitivity_l1, sensitivity_l2=sensitivity_l2,
        rec_l1=rec_l1, sensitivity_rec_l1=sensitivity_rec_l1, edit_amplification=edit_amplification,
        delta_cosine=cosine(delta, delta_p), edit_iou=edit_iou(delta, delta_p),
        edit_l1=mean_abs(cf, x), edit_l2=edit_l2, edit_l2_perturbed=edit_l2_p, edit_size_diff=np.abs(edit_l2 - edit_l2_p),
        p_cf=p_cf, p_cf_perturbed=p_cf_p, valid=p_cf < 0.5, valid_perturbed=p_cf_p < 0.5,
        same_validity=(p_cf < 0.5) == (p_cf_p < 0.5), confidence_diff=np.abs(p_cf - p_cf_p))


SUMMARY_METRICS = ("cf_l1", "cf_lpips", "cf_ssim", "sensitivity_l1", "sensitivity_rec_l1",
                   "edit_amplification", "delta_cosine", "edit_iou", "edit_l1",
                   "edit_size_diff", "confidence_diff")


def summarize(per_image: pd.DataFrame) -> pd.DataFrame:
    """One row per method and input set: validity rates, and mean and median of each metric."""
    rows = []
    for (method, inputs), group in per_image.groupby(["method", "inputs"], sort=True):
        row = {"method": method, "inputs": inputs, "sigma": group["sigma"].iloc[0], "n_pairs": len(group),
               "validity": group["valid"].mean(), "validity_perturbed": group["valid_perturbed"].mean(),
               "same_validity": group["same_validity"].mean()}
        for metric in SUMMARY_METRICS:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_median"] = group[metric].median()
        rows.append(row)
    return pd.DataFrame(rows)
