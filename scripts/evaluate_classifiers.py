"""Evaluate trained classifiers (AUROC and threshold metrics) on the cached dataset splits.

Finds every classifier under {outputs}/classifiers/{dataset}/{target}/{variant}/ (model.pt +
meta.json), runs it on the requested split of its dataset cache and reports AUROC with a
bootstrap 95% CI, AP and the metrics at the stored decision threshold. The AUROC recorded at
training time (meta.json) is shown next to it as a consistency check.

Examples (from the repository root):
    python scripts/evaluate_classifiers.py                                   # all three tasks, test split
    python scripts/evaluate_classifiers.py --tasks celeba_smiling celeba_young
    python scripts/evaluate_classifiers.py --splits val test --variants m0 --bootstrap 2000

Caches are not built here: run training (or `python -m robust_gcf.data.explore`) first.
Data root: --data-root, else $ROBUST_GCF_DATA, else ./data.
Output: {outputs}/eval/classifiers.json and .csv (one row per classifier x split).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from robust_gcf.core.paths import cache_dir
from robust_gcf.data.datasets import ImageCache, make_split_dataset
from robust_gcf.models import load_classifier
from robust_gcf.models.checkpoint import META_FILE, MODEL_FILE
from robust_gcf.training.lit_classifier import binary_metrics

DEFAULT_TASKS = ["celeba_smiling", "celeba_young", "chestmnist_effusion"]
DEFAULT_CROP = {"celeba": "center", "chestmnist": "none"}  # fallback if config.yaml is missing


def find_classifiers(outputs_root: Path, tasks, variants):
    """Directories outputs/classifiers/{dataset}/{target}/{variant} holding a saved classifier."""
    found = []
    for meta in sorted((outputs_root / "classifiers").glob(f"*/*/*/{META_FILE}")):
        d = meta.parent
        target, variant = d.parent.name, d.name
        if (d / MODEL_FILE).exists() and target in tasks and (not variants or variant in variants):
            found.append(d)
    return found


def cache_crop(clf_dir: Path, dataset: str) -> str:
    """Crop the classifier was trained with, from its resolved config.yaml."""
    cfg = clf_dir / "config.yaml"
    if cfg.exists():
        try:
            import yaml

            crop = (yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}).get("dataset", {}).get("crop")
            if crop:
                return str(crop)
        except ImportError:
            pass
    return DEFAULT_CROP[dataset]


def fast_auroc(p: np.ndarray, y: np.ndarray) -> float:
    """AUROC via the Mann-Whitney U statistic (average ranks for ties)."""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    sp = p[order]
    # average ranks over tied blocks
    starts = np.flatnonzero(np.r_[True, sp[1:] != sp[:-1]])
    ends = np.r_[starts[1:], len(sp)]
    avg = (starts + ends + 1) / 2.0  # 1-based average rank of each block
    ranks[order] = np.repeat(avg, ends - starts)
    # Mann-Whitney U statistic: sum of ranks for positives
    # AUROC = U / (n_pos * n_neg), where U = sum(ranks[y==1]) - n_pos*(n_pos+1)/2
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_ci(p: np.ndarray, y: np.ndarray, n_boot: int, seed: int, alpha: float = 0.05):
    if n_boot <= 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    scores = []
    for _ in range(n_boot):  # stratified: keeps class counts fixed
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        scores.append(fast_auroc(p[idx], y[idx]))
    lo, hi = np.nanquantile(scores, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


@torch.no_grad()
def predict(model, dataset, batch_size: int, num_workers: int, device: torch.device):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda", persistent_workers=False)
    probs, labels = [], []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        probs.append(model.predict_proba(x).float().cpu())
        labels.append(batch["label"].cpu())
    return torch.cat(probs).numpy(), torch.cat(labels).numpy().astype(np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=os.environ.get("ROBUST_GCF_DATA", "data"))
    ap.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    ap.add_argument("--variants", nargs="*", default=None, help="e.g. m0 (default: all found)")
    ap.add_argument("--splits", nargs="+", default=["test"], choices=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--bootstrap", type=int, default=1000, help="AUROC CI resamples (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke run: evaluate a random stratified subset of this many images per split")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    outputs_root, data_root = Path(args.outputs_root), Path(args.data_root)
    device = torch.device(args.device)
    clf_dirs = find_classifiers(outputs_root, set(args.tasks), args.variants)
    if not clf_dirs:
        raise SystemExit(f"no classifiers for {args.tasks} under {outputs_root / 'classifiers'}")
    missing = set(args.tasks) - {d.parent.name for d in clf_dirs}
    if missing:
        print(f"[eval] no saved classifier for: {', '.join(sorted(missing))}")

    rows, caches = [], {}
    for d in clf_dirs:
        model = load_classifier(d, map_location="cpu").to(device)
        meta = model.meta
        target, dataset = meta.target, meta.target.dataset
        key = (dataset, int(meta.cache_resolution), cache_crop(d, dataset))
        if key not in caches:
            path = cache_dir(data_root, *key)
            try:
                caches[key] = ImageCache(path)
            except FileNotFoundError as e:
                raise SystemExit(f"[eval] {e}\n  build it first (train once, or robust_gcf.data.explore)")
        cache = caches[key]

        for split in args.splits:
            t0 = time.time()
            ds = make_split_dataset(cache, target, split)
            if args.limit and args.limit < len(ds):
                ds = make_split_dataset(cache, target, split, subsample=args.limit / len(ds), seed=args.seed)
            p, y = predict(model, ds, args.batch_size, args.num_workers, device)
            m = binary_metrics(p, y, meta.threshold)
            lo, hi = bootstrap_ci(p, y, args.bootstrap, args.seed)
            stored = meta.metrics.get(f"{split}/auroc")
            rows.append({
                "dataset": dataset, "target": target.name, "variant": meta.variant, "split": split,
                "n": m["n"], "pos_frac": m["pos_frac"],
                "auroc": m["auroc"], "auroc_ci_low": lo, "auroc_ci_high": hi,
                "auroc_at_training": stored, "ap": m["ap"],
                "threshold": m["threshold"], "threshold_method": meta.threshold_method,
                "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
                "tpr": m["tpr"], "tnr": m["tnr"], "f1": m["f1"],
                "classifier_dir": str(d),
            })
            print(f"[eval] {target.name}/{meta.variant} {split}: n={m['n']}  AUROC={m['auroc']:.4f} "
                  f"[{lo:.4f}, {hi:.4f}]  (at training: {stored if stored is None else f'{stored:.4f}'})  "
                  f"bal.acc={m['balanced_accuracy']:.4f} @ t={m['threshold']:.3f}  ({time.time() - t0:.0f}s)")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n{:<22} {:<10} {:<6} {:>7} {:>8} {:>19} {:>8} {:>9}".format(
        "target", "variant", "split", "n", "AUROC", "95% CI", "AP", "bal.acc"))
    for r in rows:
        print("{:<22} {:<10} {:<6} {:>7} {:>8.4f} {:>19} {:>8.4f} {:>9.4f}".format(
            r["target"], r["variant"], r["split"], r["n"], r["auroc"],
            f"[{r['auroc_ci_low']:.4f}, {r['auroc_ci_high']:.4f}]", r["ap"], r["balanced_accuracy"]))

    out = outputs_root / "eval"
    out.mkdir(parents=True, exist_ok=True)
    clean = [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()} for r in rows]
    (out / "classifiers.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")
    with open(out / "classifiers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(clean)
    print(f"\n[eval] saved {out / 'classifiers.json'} and {out / 'classifiers.csv'}")


if __name__ == "__main__":
    main()
