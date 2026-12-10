"""E2: judge the stored M0 CFs of one task with every classifier variant (model robustness).

Examples (from the repository root):
    python scripts/evaluate_model_changes.py --task celeba_smiling --methods gcd hvae revise
    python scripts/evaluate_model_changes.py --task celeba_smiling --methods revise --variants seed_1 seed_2

Needs the CFs (scripts/generate_cfs.py) and the variants (scripts/train_classifier.py
variant=seed seed=k). Nothing is regenerated. See robust_gcf/evaluation/e2.py for the metrics.
Output: outputs/metrics/{dataset}/{target}/, updated in place (rows of other methods, input sets
or variants are kept):
    e2_per_image.csv     one row per method, input set, variant and image
    e2_by_variant.csv    validity and invalidation rate per method, input set and variant
    e2_by_change.csv     the same over the instances of each kind of change (mean, std, min, max)
"""
import argparse

import pandas as pd

from robust_gcf.cf import cf_dir, is_finished
from robust_gcf.core.paths import metrics_dir
from robust_gcf.core.task import load_task
from robust_gcf.evaluation.experiment_model_changes import (evaluate_under_variant, find_variants, summarize_changes,
                                      summarize_variants)
from robust_gcf.evaluation.tables import update_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="celeba_smiling")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--inputs", nargs="+", default=["clean"], help="input sets whose CFs are judged")
    ap.add_argument("--variants", nargs="*", default=None, help="default: every variant found except m0")
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    ctx = load_task(args.task, args.outputs_root, args.data_root)
    variants = args.variants or find_variants(ctx)
    if not variants:
        raise SystemExit(f"[e2] no classifier variants for {args.task}; train them with "
                         f"python scripts/train_classifier.py task={args.task} variant=seed seed=1")
    print(f"[e2] {args.task}: variants {', '.join(variants)}")

    tables = []
    for inputs in args.inputs:
        for method in args.methods:
            folder = cf_dir(ctx, method, inputs)
            if not is_finished(folder):
                print(f"[e2] {method}, {inputs}: no CFs at {folder}; skipped")
                continue
            for variant in variants:
                tables.append(evaluate_under_variant(folder, ctx, variant, args.device))
    if not tables:
        raise SystemExit("[e2] nothing to evaluate")

    out = metrics_dir(ctx.outputs_root, ctx.dataset, ctx.name)
    per_image = update_csv(out / "e2_per_image.csv", pd.concat(tables, ignore_index=True),
                           ["method", "inputs", "variant", "eval_id"])
    by_variant = update_csv(out / "e2_by_variant.csv", summarize_variants(per_image),
                            ["method", "inputs", "variant"])
    by_change = update_csv(out / "e2_by_change.csv", summarize_changes(by_variant),
                           ["method", "inputs", "change"])
    for row in by_change.itertuples():
        print(f"[e2] {row.method}, {row.inputs}, {row.change} ({row.n_instances} models): validity "
              f"{row.validity_mean:.3f} ± {row.validity_std:.3f} (min {row.validity_min:.3f})")
    print(f"[e2] wrote e2_per_image.csv, e2_by_variant.csv and e2_by_change.csv to {out}")


if __name__ == "__main__":
    main()
