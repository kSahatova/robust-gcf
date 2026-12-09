"""Calibrate the Gaussian noise levels for E1 and store the perturbed copies of the evaluation set.

Per task: sweep sigma over --sigmas, record the share of images passing the filter (M0's
prediction unchanged and |dp| < 0.05, centered probability), take sigma_max = the largest sigma
at which at least --min-pass-rate pass, then store the copies at --levels (default: sigma_max / 2
and sigma_max). The copies hold --n-images (30) drawn from the images passing every level.

Examples (from the repository root):
    python scripts/build_perturbations.py                          # all three tasks
    python scripts/build_perturbations.py --tasks celeba_young --sweep-only
    python scripts/build_perturbations.py --tasks chestmnist_effusion         --sigmas 0.001 0.002 0.003 0.004 0.005 0.01                # finer grid (fragile M0)
    python scripts/build_perturbations.py --levels 0.005 0.01      # fixed levels, no sweep

Output: outputs/evalsets/{dataset}/{target}/sigma_sweep.csv and perturbed/gaussian_{sigma}/
(manifest.parquet, images.npy, perturbation.json). Make CFs from a copy with
    python scripts/generate_cfs.py --method gcd --task celeba_smiling --inputs gaussian_0.01
"""
import argparse

from robust_gcf.core.paths import evalset_dir
from robust_gcf.core.task import load_task
from robust_gcf.data.perturbations import (MIN_PASS_RATE, N_IMAGES, SIGMAS, SWEEP_FILE, PerturbedSet,
                                           build_perturbed_sets, choose_sigma_max, sweep_sigma)

TASKS = ["celeba_smiling", "celeba_young", "chestmnist_effusion"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--sigmas", nargs="+", type=float, default=list(SIGMAS), help="levels of the sweep")
    ap.add_argument("--n-draws", type=int, default=10, help="noise draws per image in the sweep")
    ap.add_argument("--min-pass-rate", type=float, default=MIN_PASS_RATE)
    ap.add_argument("--levels", nargs="+", type=float, default=None,
                    help="levels to store; default: sigma_max / 2 and sigma_max from the sweep")
    ap.add_argument("--n-images", type=int, default=N_IMAGES,
                    help="images per copy, drawn from those passing every level (0: all of them)")
    ap.add_argument("--sweep-only", action="store_true", help="write sigma_sweep.csv, store no copies")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    for task in args.tasks:
        ctx = load_task(task, args.outputs_root, args.data_root)
        levels = args.levels
        if levels is None or args.sweep_only:
            sweep = sweep_sigma(ctx, args.sigmas, args.seed, args.n_draws, args.device)
            sweep.to_csv(evalset_dir(ctx.outputs_root, ctx.dataset, ctx.name) / SWEEP_FILE, index=False)
            print(f"[perturb] {task}: sweep ({sweep['n_images'].iloc[0]} images x {args.n_draws} draws)")
            print(sweep.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
            sigma_max = choose_sigma_max(sweep, args.min_pass_rate)
            print(f"[perturb] {task}: sigma_max = {sigma_max} (pass rate >= {args.min_pass_rate})")
            if sigma_max is None:
                print(f"[perturb] {task}: no sigma passes; store a level by hand with --levels")
                continue
            levels = [round(sigma_max / 2, 6), sigma_max]
        if args.sweep_only:
            continue
        for out in build_perturbed_sets(ctx, levels, args.seed, args.n_images or None, args.device, args.overwrite):
            spec = PerturbedSet(out).spec
            print(f"[perturb] {task}: sigma {spec.sigma:g}: {spec.n_pass_level} of {spec.n_evalset} pass, "
                  f"{spec.n_pass_all} pass every level, {spec.n_kept} stored -> {out}")


if __name__ == "__main__":
    main()
