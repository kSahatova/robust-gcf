"""Select and store the evaluation set (fixed once, before any CF is generated).

Rule: test split, label 1, predicted positive by M0 with confidence >= 0.7 measured relative
to the stored threshold (centered), then 100 drawn at random with --seed.

Examples (from the repository root):
    python scripts/build_evalset.py                              # all three tasks
    python scripts/build_evalset.py --tasks celeba_young
    python scripts/build_evalset.py --overwrite                  # only before any CF exists
    python scripts/build_evalset.py --reduce-to 50               # keep a seeded random 50 of the stored set

Output: outputs/evalsets/{dataset}/{target}/ (manifest.parquet, images.npy, evalset.json).
"""
import argparse

from robust_gcf.core.task import load_task
from robust_gcf.data.evalset import build_evalset, load_evalset, reduce_evalset

TASKS = ["celeba_smiling", "celeba_young", "chestmnist_effusion"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--min-confidence", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--reduce-to", type=int, default=None,
                    help="instead of building: keep this many images of the stored set (full set kept in full_n{N}/)")
    args = ap.parse_args()

    for task in args.tasks:
        ctx = load_task(task, args.outputs_root, args.data_root)
        if args.reduce_to is not None:
            out = reduce_evalset(ctx, args.reduce_to)
            print(f"[evalset] {task}: reduced to {load_evalset(ctx).spec.n} images -> {out}")
            continue
        out = build_evalset(ctx, args.n, args.min_confidence, args.seed, batch_size=args.batch_size,
                            num_workers=args.num_workers, device=args.device, overwrite=args.overwrite)
        es = load_evalset(ctx)
        s = es.spec
        p = es.items["p_m0"]
        print(f"[evalset] {task}: {s.n} of {s.n_candidates} candidates ({s.n_positive} positives in "
              f"{s.split}), t={s.classifier_threshold:.3f}, raw p in [{p.min():.3f}, {p.max():.3f}] -> {out}")


if __name__ == "__main__":
    main()
