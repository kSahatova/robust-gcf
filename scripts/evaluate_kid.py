"""Plausibility of each method's CFs on one task: KID to real test images of the CF class.

Examples (from the repository root):
    python scripts/evaluate_kid.py --task celeba_smiling --methods hvae revise
    python scripts/evaluate_kid.py --task chestmnist_effusion --methods hvae revise --inputs clean gaussian_0.003

Needs the CFs (scripts/generate_cfs.py), the image cache and torch-fidelity (Inception weights are
downloaded on first use). See robust_gcf/evaluation/kid.py for the metric. Output, updated in place
(other methods and input sets are kept): outputs/metrics/{dataset}/{target}/kid.csv, one row per
method and input set (kid, kid_lo, kid_hi: 95% bootstrap interval; n_cfs, n_reference).
"""
import argparse

import pandas as pd

from robust_gcf.cf import cf_dir, is_finished, load_cfs
from robust_gcf.core.paths import metrics_dir
from robust_gcf.core.task import load_task, pick_device
from robust_gcf.evaluation.kid import REFERENCE_SIZE, inception_features, kid_with_interval, reference_images
from robust_gcf.evaluation.tables import update_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="celeba_smiling")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--inputs", nargs="+", default=["clean"], help="input sets")
    ap.add_argument("--n-reference", type=int, default=REFERENCE_SIZE)
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    ctx = load_task(args.task, args.outputs_root, args.data_root)
    device = pick_device(args.device)
    reference = inception_features(reference_images(ctx, args.n_reference), device)
    print(f"[kid] {args.task}: {len(reference)} reference images (test, label 0)")

    rows = []
    for inputs in args.inputs:
        for method in args.methods:
            folder = cf_dir(ctx, method, inputs)
            if not is_finished(folder):
                print(f"[kid] {method}, {inputs}: no CFs; skipped")
                continue
            cfs = load_cfs(folder)[0]
            value, lo, hi = kid_with_interval(inception_features(cfs, device), reference)
            print(f"[kid] {method}, {inputs}: KID {value:.4f} [{lo:.4f}, {hi:.4f}] ({len(cfs)} CFs)")
            rows.append({"method": method, "inputs": inputs, "kid": value, "kid_lo": lo, "kid_hi": hi,
                         "n_cfs": len(cfs), "n_reference": len(reference)})
    if not rows:
        raise SystemExit("[kid] nothing to evaluate")
    out = metrics_dir(ctx.outputs_root, ctx.dataset, ctx.name) / "kid.csv"
    update_csv(out, pd.DataFrame(rows), ["method", "inputs"])
    print(f"[kid] wrote {out}")


if __name__ == "__main__":
    main()
