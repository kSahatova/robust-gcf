"""Store each method's reconstructions (its generative model with no edit) of the inputs of its
finished CF runs: the baseline for E1's sensitivity (scripts/evaluate_input_changes.py).

Uses the settings, images and per-image seeds of each CF run (its config.json), so no
--method-config is needed. Runs in the method's environment, like scripts/generate_cfs.py.
GCD's reconstruction is one encode and one render per image (about 1/20 of a CF): use the GPU.

Examples (from the repository root):
    python scripts/reconstruct_inputs.py --task celeba_smiling --methods hvae revise
    python scripts/reconstruct_inputs.py --task celeba_smiling --methods gcd --inputs clean gaussian_0.01

Output: next to the CFs, outputs/cfs/{dataset}/{target}/{inputs}/{method}/
    reconstructions.npy, reconstructions.json
"""
import argparse
import logging

from robust_gcf.cf import cf_dir, is_finished
from robust_gcf.cf.generate import RECONSTRUCTIONS_INFO, reconstruct_inputs
from robust_gcf.core.paths import evalset_dir
from robust_gcf.core.task import load_task
from robust_gcf.data.perturbations import SPEC


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="celeba_smiling")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--inputs", nargs="*", default=None,
                    help="input sets (default: clean and every stored perturbed copy)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true", help="replace stored reconstructions")
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    ctx = load_task(args.task, args.outputs_root, args.data_root)
    inputs = args.inputs or ["clean"] + sorted(
        spec.parent.name for spec in (evalset_dir(ctx.outputs_root, ctx.dataset, ctx.name) / "perturbed").glob(f"*/{SPEC}"))
    for method in args.methods:
        for name in inputs:
            folder = cf_dir(ctx, method, name)
            if not is_finished(folder):
                print(f"[reconstruct] {method}, {name}: no CFs; skipped")
                continue
            if (folder / RECONSTRUCTIONS_INFO).exists() and not args.overwrite:
                print(f"[reconstruct] {method}, {name}: already stored; skipped (--overwrite replaces)")
                continue
            reconstruct_inputs(ctx, folder, args.batch_size, args.device, overwrite=args.overwrite)
            print(f"[reconstruct] {method}, {name}: saved to {folder}")


if __name__ == "__main__":
    main()
