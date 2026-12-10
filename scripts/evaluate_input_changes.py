"""E1: compare each method's clean CFs with its CFs of the perturbed copies (input robustness).

Examples (from the repository root):
    python scripts/evaluate_input_changes.py --task celeba_smiling --methods hvae revise gcd
    python scripts/evaluate_input_changes.py --task chestmnist_effusion --methods revise --levels gaussian_0.003

Needs, per method, the clean CFs made with --same-images-as and the CFs of each perturbed copy
(scripts/generate_cfs.py). Pairs are matched by eval_id. See robust_gcf/evaluation/e1.py for the
metrics. Output: outputs/metrics/{dataset}/{target}/, updated in place (other methods and levels
are kept):
    e1_per_image.csv     one row per method, perturbed input set and image
    e1_summary.csv       per method and input set: validity rates, mean and median of each metric
"""
import argparse

import pandas as pd

from robust_gcf.cf import cf_dir, is_finished
from robust_gcf.core.paths import evalset_dir, metrics_dir
from robust_gcf.core.task import load_task
from robust_gcf.data.perturbations import SPEC
from robust_gcf.evaluation.experiment_input_changes import evaluate_pairs, summarize
from robust_gcf.evaluation.tables import update_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="celeba_smiling")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--levels", nargs="*", default=None,
                    help="perturbed input sets, e.g. gaussian_0.01 (default: every stored copy)")
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    ctx = load_task(args.task, args.outputs_root, args.data_root)
    levels = args.levels or sorted(spec.parent.name for spec in
                                   (evalset_dir(ctx.outputs_root, ctx.dataset, ctx.name) / "perturbed").glob(f"*/{SPEC}"))
    tables = []
    for method in args.methods:
        if not is_finished(cf_dir(ctx, method, "clean")):
            print(f"[e1] {method}: no clean CFs; skipped")
            continue
        for inputs in levels:
            if not is_finished(cf_dir(ctx, method, inputs)):
                print(f"[e1] {method}, {inputs}: no CFs; skipped")
                continue
            try:
                per_image = evaluate_pairs(ctx, method, inputs, args.device)
            except ValueError as error:
                print(f"[e1] {method}, {inputs}: skipped: {error}")
                continue
            n_unpaired = per_image.attrs.get("n_unpaired", 0)
            if n_unpaired:
                print(f"[e1] {method}, {inputs}: {n_unpaired} images have no clean CF "
                      f"(make the clean CFs with --same-images-as {inputs})")
            tables.append(per_image)
    tables = [t for t in tables if len(t)]
    if not tables:
        raise SystemExit("[e1] nothing to evaluate")

    out = metrics_dir(ctx.outputs_root, ctx.dataset, ctx.name)
    per_image = update_csv(out / "e1_per_image.csv", pd.concat(tables, ignore_index=True),
                           ["method", "inputs", "eval_id"])
    summary = update_csv(out / "e1_summary.csv", summarize(per_image), ["method", "inputs"])
    for row in summary.itertuples():
        print(f"[e1] {row.method}, {row.inputs} ({row.n_pairs} pairs): cf L1 {row.cf_l1_mean:.4f}, "
              f"sensitivity {row.sensitivity_l1_median:.2f} (rec. {row.sensitivity_rec_l1_median:.2f}; median), delta cos {row.delta_cosine_mean:.3f}, "
              f"edit IoU {row.edit_iou_mean:.3f}, LPIPS {row.cf_lpips_mean:.4f}, SSIM {row.cf_ssim_mean:.3f}, "
              f"same validity {row.same_validity:.2f}, |dp| {row.confidence_diff_mean:.4f}")
    print(f"[e1] wrote e1_per_image.csv and e1_summary.csv to {out}")


if __name__ == "__main__":
    main()
