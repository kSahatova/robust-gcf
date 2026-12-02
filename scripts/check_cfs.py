"""Check the counterfactuals of a method in cf_methods/ on a task's evaluation set.

Examples (from the repository root):
    python scripts/check_cfs.py --method gcd --task celeba_smiling                # check a stored run
    python scripts/check_cfs.py --method gcd --task celeba_smiling --generate --max-images 8
                                                                                  # trial run, then check it

--generate needs cf_methods/{method}/wrapper.py with `build_method() -> CFMethod`, and that
method's environment. Checking alone needs only the stored files and the classifier.
Output (in the run folder, outputs/cfs/...): check.csv (one row per image), check.png
(factual | CF | absolute difference). Exit code 1 if the run is inconsistent.
Needs the `viz` extra (matplotlib).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # cf_methods/

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robust_gcf.cf import generate_cfs, load_method, load_run, run_dir
from robust_gcf.cf.check import check_run, summarize
from robust_gcf.core.task import load_task
from robust_gcf.data.evalset import load_evalset


def plot_examples(factuals: np.ndarray, cfs: np.ndarray, per_image, title: str):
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
    ap.add_argument("--method", required=True, help="folder name in cf_methods/")
    ap.add_argument("--task", default="celeba_smiling")
    ap.add_argument("--run-seed", type=int, default=0)
    ap.add_argument("--max-images", type=int, default=None, help="trial run on the first n images")
    ap.add_argument("--generate", action="store_true", help="run the method first")
    ap.add_argument("--overwrite", action="store_true", help="with --generate: replace an existing run")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-show", type=int, default=8, help="images in check.png")
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    ctx = load_task(args.task, args.outputs_root, args.data_root)
    if args.generate:
        out_dir = generate_cfs(load_method(args.method), ctx, args.run_seed, args.batch_size, args.device,
                               args.overwrite, args.max_images)
    else:
        out_dir = run_dir(ctx, args.method, args.run_seed, args.max_images)

    per_image, problems = check_run(out_dir, ctx, args.device)
    for problem in problems:
        print(f"[check] PROBLEM: {problem}")
    if not per_image.empty:
        for name, value in summarize(per_image).items():
            print(f"[check] {name}: {value:.4g}")
        per_image.to_csv(out_dir / "check.csv", index=False)

        shown = np.arange(min(args.n_show, len(per_image)))
        fig = plot_examples(load_evalset(ctx).tensor(shown).numpy(), load_run(out_dir)[0][shown],
                            per_image.iloc[shown], f"{args.method}, {args.task}")
        fig.savefig(out_dir / "check.png", dpi=120)
        print(f"[check] wrote check.csv and check.png to {out_dir}")
    print("[check] consistent" if not problems else "[check] NOT consistent")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
