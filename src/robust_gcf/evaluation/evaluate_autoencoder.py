"""How well an image VAE reconstructs images: decode(encode(x)), the posterior mean (REVISE's start).

    python -m robust_gcf.evaluation.evaluate_autoencoder --dataset chestmnist --name torch_vae
    python -m robust_gcf.evaluation.evaluate_autoencoder --dataset celeba --name torch_vae_pretrained \\
        --images evalset --task celeba_smiling

Images (--images): the first --n images of the "val" (default) or "train" split, from the cache at
the VAE's resolution and crop; or "evalset": a task's evaluation set (the images REVISE explains).
The test split is not read directly: the evaluation sets are drawn from it.

Per image: MSE, PSNR and L1 (pixel values in [0, 1]). With --task, also M0's probability for the
original and the reconstruction, and whether both get the same prediction: where they differ,
the VAE alone already changes M0's decision.

Output: outputs/autoencoders/{dataset}/{name}/evaluation/{images}/
    summary.json   means over the images (and the settings)
    per_image.csv  one row per image
    examples.png   the first --n-show originals (top row) and their reconstructions (bottom row)
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from robust_gcf.core.logs import setup_logging
from robust_gcf.core.paths import autoencoder_dir, cache_dir
from robust_gcf.core.task import TaskContext, default_data_root, load_task, pick_device
from robust_gcf.data.datasets import ImageCache
from robust_gcf.data.evalset import load_evalset
from robust_gcf.data.preprocessing import to_float_chw
from robust_gcf.models.autoencoder import Autoencoder, load_autoencoder

log = logging.getLogger(__name__)
SPLITS = ("val", "train")


def load_images(ae: Autoencoder, images: str, n: Optional[int], data_root: Path,
                ctx: Optional[TaskContext] = None):
    """(images (N, C, R, R) in [0, 1] at the VAE's resolution, their ids)."""
    meta = ae.meta
    if images == "evalset":
        if ctx is None:
            raise ValueError("--images evalset needs --task")
        evalset = load_evalset(ctx)
        other_resolution = meta.cache_resolution != evalset.spec.cache_resolution
        x = evalset.tensor(cache=ctx.cache(meta.cache_resolution) if other_resolution else None)
        return x[:n], evalset.eval_ids[:n]
    if images not in SPLITS:
        raise ValueError(f"--images must be one of {SPLITS + ('evalset',)}, got {images!r}")
    cache = ImageCache(cache_dir(data_root, meta.dataset, meta.cache_resolution, meta.crop))
    rows = cache.index[cache.index["split"] == images].head(n)
    x = torch.stack([to_float_chw(cache.images[i]) for i in rows["cache_index"]])
    return x, rows["image_id"].to_numpy()


@torch.no_grad()
def evaluate_reconstructions(ae: Autoencoder, x: torch.Tensor, ctx: Optional[TaskContext] = None,
                             batch_size: int = 64):
    """(one row per image, reconstructions). With `ctx`, M0 scores originals and reconstructions."""
    device = next(ae.parameters()).device
    classifier = ctx.classifier(device) if ctx is not None else None
    rows, reconstructions = [], []
    for batch in x.split(batch_size):
        batch = batch.to(device)
        rec = ae.decode(ae.encode(batch))
        error = (rec - batch).flatten(1)
        mse = error.pow(2).mean(1)
        row = {"mse": mse, "psnr": 10 * torch.log10(1 / mse.clamp_min(1e-10)), "l1": error.abs().mean(1)}
        if classifier is not None:
            row["p_original"], row["p_reconstruction"] = classifier.predict_proba(batch), classifier.predict_proba(rec)
        rows.append({k: v.cpu().numpy() for k, v in row.items()})
        reconstructions.append(rec.cpu())
    per_image = pd.DataFrame({k: np.concatenate([r[k] for r in rows]) for k in rows[0]})
    if ctx is not None:
        per_image["same_prediction"] = ((per_image["p_original"] >= ctx.threshold)
                                        == (per_image["p_reconstruction"] >= ctx.threshold))
    return per_image, torch.cat(reconstructions)


def summarize(per_image: pd.DataFrame) -> dict:
    summary = {"n_images": len(per_image), **{f"mean_{c}": float(per_image[c].mean()) for c in ("mse", "psnr", "l1")}}
    if "same_prediction" in per_image:
        summary["same_prediction_rate"] = float(per_image["same_prediction"].mean())
        summary["mean_abs_p_change"] = float((per_image["p_reconstruction"] - per_image["p_original"]).abs().mean())
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--name", required=True, help="autoencoder name, e.g. torch_vae")
    ap.add_argument("--images", default="val", help="val | train | evalset (needs --task)")
    ap.add_argument("--task", default=None, help="score originals and reconstructions with this task's M0")
    ap.add_argument("--n", type=int, default=1000, help="first n images (default 1000)")
    ap.add_argument("--n-show", type=int, default=16, help="images in examples.png")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    setup_logging()

    device = pick_device(args.device)
    ae_dir = autoencoder_dir(args.outputs_root, args.dataset, args.name)
    ae = load_autoencoder(ae_dir, map_location=device)
    ctx = load_task(args.task, args.outputs_root, args.data_root) if args.task else None
    data_root = Path(args.data_root) if args.data_root else default_data_root()

    x, ids = load_images(ae, args.images, args.n, data_root, ctx)
    log.info(f"{args.dataset}/{args.name}: reconstructing {len(x)} {args.images} images at {ae.resolution} px")
    per_image, reconstructions = evaluate_reconstructions(ae, x, ctx, args.batch_size)
    per_image.insert(0, "image", ids)
    summary = summarize(per_image)

    out = ae_dir / "evaluation" / args.images
    out.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(out / "per_image.csv", index=False)
    (out / "summary.json").write_text(json.dumps({**summary, "settings": vars(args)}, indent=2), encoding="utf-8")
    from torchvision.utils import save_image

    shown = min(args.n_show, len(x))
    save_image(torch.cat([x[:shown], reconstructions[:shown]]), out / "examples.png", nrow=shown)
    log.info(", ".join(f"{k} {v:.4g}" for k, v in summary.items()))
    log.info(f"wrote summary.json, per_image.csv and examples.png to {out}")


if __name__ == "__main__":
    main()
