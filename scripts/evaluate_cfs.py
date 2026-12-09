"""Evaluate stored counterfactuals of one or more methods on a task. Only reads; never generates.

Example (from the repository root):
    python scripts/evaluate_cfs.py --task celeba_smiling --methods gcd

Needs the CFs from scripts/generate_cfs.py, the evaluation set and M0 (not the methods' environments).
Output: outputs/metrics/{dataset}/{target}/
    per_image.csv             one row per method, input set and image
    summary.csv               one row per method and input set
    examples_{inputs}_{method}.png   factual | CF | absolute difference, first --n-show images
Exit code 1 if CFs are missing or inconsistent.
Needs the `viz` extra (matplotlib).
"""
import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from robust_gcf.cf import cf_dir, evaluate_cfs, is_finished, load_cfs, summarize
from robust_gcf.core.paths import metrics_dir
from robust_gcf.core.task import load_task
from robust_gcf.data.perturbations import load_inputs


def plot_examples(factuals: np.ndarray, cfs: np.ndarray, per_image: pd.DataFrame, title: str):
    """One row per image: factual, CF, absolute difference (each scaled to its own maximum)."""
    fig, axes = plt.subplots(len(cfs), 3, figsize=(6, 2.2 * len(cfs) + 0.4), squeeze=False,
                             layout="constrained")
    for row, factual, cf, stats in zip(axes, factuals, cfs, per_image.itertuples()):
        difference = np.abs(cf - factual).mean(0)
        row[0].imshow(factual.transpose(1, 2, 0).squeeze(), cmap="gray", vmin=0, vmax=1)
        row[1].imshow(cf.transpose(1, 2, 0).squeeze(), cmap="gray", vmin=0, vmax=1)
        row[2].imshow(difference, cmap="magma")
        row[0].set_title(f"id {stats.eval_id}: p={stats.p_factual:.2f}", fontsize=8)
        row[1].set_title(f"p={stats.p_cf:.2f} ({'flipped' if stats.success else 'not flipped'})", fontsize=8)
        row[2].set_title(f"max change {difference.max():.2f}", fontsize=8)
        for ax in row:
            ax.set_axis_off()
    fig.suptitle(title, fontsize=9)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="celeba_smiling")
    ap.add_argument("--methods", nargs="+", required=True, help="folder names in cf_methods/")
    ap.add_argument("--inputs", nargs="+", default=["clean"], help="input sets")
    ap.add_argument("--n-show", type=int, default=8, help="images per example figure")
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    ctx = load_task(args.task, args.outputs_root, args.data_root)
    out = metrics_dir(ctx.outputs_root, ctx.dataset, ctx.name)
    out.mkdir(parents=True, exist_ok=True)
    tables, summaries, failed = [], [], False
    for inputs in args.inputs:
        for method in args.methods:
            cfs_folder = cf_dir(ctx, method, inputs)
            label = f"{method}, {inputs}"
            if not is_finished(cfs_folder):
                print(f"[evaluate] {label}: no CFs at {cfs_folder}; generate them with\n"
                      f"    python scripts/generate_cfs.py --method {method} --task {args.task} --inputs {inputs}")
                failed = True
                continue

            per_image, problems = evaluate_cfs(cfs_folder, ctx, args.device)
            for problem in problems:
                print(f"[evaluate] {label}: PROBLEM: {problem}")
            failed = failed or bool(problems)
            if per_image.empty:
                continue
            summary = summarize(per_image)
            print(f"[evaluate] {label}: " + ", ".join(f"{k} {v:.4g}" for k, v in summary.items()))
            tables.append(per_image)
            summaries.append({"method": method, "inputs": inputs, **summary})

            # CFs and per_image rows share one order; factuals are found by eval_id, since a CF set
            # may cover only some images of its input set (--same-images-as)
            shown = np.arange(min(args.n_show, len(per_image)))
            input_set = load_inputs(ctx, inputs)
            position_of = {eval_id: i for i, eval_id in enumerate(input_set.eval_ids)}
            factuals = input_set.tensor([position_of[i] for i in per_image["eval_id"].iloc[shown]]).numpy()
            fig = plot_examples(factuals, load_cfs(cfs_folder)[0][shown], per_image.iloc[shown],
                                f"{label}, {args.task}")
            fig.savefig(out / f"examples_{inputs}_{method}.png", dpi=120)
            plt.close(fig)

    if tables:
        pd.concat(tables).to_csv(out / "per_image.csv", index=False)
        pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
        print(f"[evaluate] wrote per_image.csv, summary.csv and example figures to {out}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
