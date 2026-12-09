"""Plot evaluation-set images next to their perturbed copies, with sigma and M0's probability.

One row per image: the original, the copy at each stored sigma, and the noise of the largest
sigma (x' - x averaged over channels, colour range +-3 std so it is visible; the copies
themselves look unchanged). Clipping to [0, 1] shows as one-sided noise in black or white regions.
p is M0's centered probability (threshold at 0.5), as used by the filter; dp = p' - p.

Examples (from the repository root):
    python scripts/plot_perturbations.py                         # all three tasks, 8 images each
    python scripts/plot_perturbations.py --tasks celeba_young --n-show 12

Output: outputs/evalsets/{dataset}/{target}/perturbations.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robust_gcf.core.paths import evalset_dir
from robust_gcf.core.task import load_task
from robust_gcf.data.evalset import load_evalset
from robust_gcf.data.perturbations import SPEC, PerturbedSet

TASKS = ["celeba_smiling", "celeba_young", "chestmnist_effusion"]


def load_copies(ctx):
    """The task's stored perturbed copies, smallest sigma first."""
    folders = (evalset_dir(ctx.outputs_root, ctx.dataset, ctx.name) / "perturbed").glob(f"*/{SPEC}")
    return sorted((PerturbedSet(spec.parent) for spec in folders), key=lambda copy: copy.spec.sigma)


def show(ax, image, title):
    ax.imshow(image.transpose(1, 2, 0).squeeze(), cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=8)
    ax.set_axis_off()


def plot_perturbations(originals: np.ndarray, copies, n_show: int, title: str):
    """originals: float (N, C, R, R) in the order of the copies' eval_ids."""
    n_rows, n_cols = min(n_show, len(originals)), len(copies) + 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.1 * n_cols, 2.3 * n_rows + 0.5), squeeze=False,
                             layout="constrained")
    largest = copies[-1]
    for i, row in enumerate(axes):
        items = copies[0].items.iloc[i]
        show(row[0], originals[i], f"id {items.eval_id}: original\np = {items.p_centered:.3f}")
        for ax, copy in zip(row[1:], copies):
            p_new = copy.items["p_centered_perturbed"].iloc[i]
            show(ax, copy.images[i], f"σ = {copy.spec.sigma:g}\np = {p_new:.3f} (dp {p_new - items.p_centered:+.3f})")
        sigma = largest.spec.sigma
        noise = (largest.images[i] - originals[i]).mean(0)  # channel mean: std sigma / sqrt(C)
        limit = 3 * sigma / np.sqrt(len(originals[i]))
        row[-1].imshow(noise, cmap="RdBu_r", vmin=-limit, vmax=limit)
        row[-1].set_title(f"noise at σ = {sigma:g}\n(channel mean, ±3 std)", fontsize=8)
        row[-1].set_axis_off()
    fig.suptitle(title, fontsize=9)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--n-show", type=int, default=8, help="images (rows) per figure")
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    args = ap.parse_args()

    for task in args.tasks:
        ctx = load_task(task, args.outputs_root, args.data_root)
        copies = load_copies(ctx)
        if not copies:
            print(f"[plot] {task}: no perturbed copies; run scripts/build_perturbations.py first")
            continue
        if any(not np.array_equal(copy.eval_ids, copies[0].eval_ids) for copy in copies):
            raise ValueError(f"{task}: the perturbed copies hold different images; rebuild them together")
        evalset = load_evalset(ctx)
        position_of = {eval_id: i for i, eval_id in enumerate(evalset.eval_ids)}
        positions = [position_of[eval_id] for eval_id in copies[0].eval_ids]
        spec = copies[0].spec
        title = (f"{task}: {spec.n_kept} images, drawn from the {spec.n_pass_all} of {len(evalset)} passing every "
                 f"level\np = M0's centered "
                 f"probability (positive if ≥ 0.5; raw threshold {ctx.threshold:.3f})")
        fig = plot_perturbations(evalset.tensor(positions).numpy(), copies, args.n_show, title)
        out = evalset_dir(ctx.outputs_root, ctx.dataset, ctx.name) / "perturbations.png"
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"[plot] {task}: {min(args.n_show, len(copies[0]))} images -> {out}")


if __name__ == "__main__":
    main()
