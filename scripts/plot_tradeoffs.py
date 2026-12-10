"""Trade-off figures of E1, one panel per task and one point per method (95% bootstrap intervals).

    proximity     x: L1(x, x_cf) of the clean CF (mean)            y: 1 - edit IoU at sigma_max (mean)
                  Is a method stable only because it makes large, generic edits?
    plausibility  x: KID of the clean CFs                          y: edit amplification at sigma_max,
                  d(x_cf, x'_cf) / d(rec(x), rec(x')) (median: heavy-tailed, as in the E1 table);
                  dashed line at 1: the CF is as stable as the reconstruction it is built from
                  Is the stability inherited from the autoencoder, or added by the explanation?

Lower is better on every axis. sigma_max is the largest noise level of the task in E1; the E1
values are over the images paired at that level, the CF L1 over the same images.

Examples (from the repository root):
    python scripts/plot_tradeoffs.py
    python scripts/plot_tradeoffs.py --figures proximity --tasks celeba_smiling celeba_young

Reads outputs/metrics/{dataset}/{task}/e1_per_image.csv (scripts/evaluate_input_changes.py) and
kid.csv (scripts/evaluate_kid.py). Output: outputs/figures/tradeoff_{figure}.pdf and .png, and the
plotted points in tradeoff_{figure}.csv.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from robust_gcf.core.paths import metrics_dir
from robust_gcf.core.task import load_task
from robust_gcf.viz.pareto import bootstrap_interval, pareto_panels

TASKS = ["celeba_smiling", "celeba_young", "chestmnist_effusion"]
FIGURES = {
    "proximity": {"x_label": r"Proximity: L1$(x, x_{cf})$",
                  "y_label": r"Instability: 1 $-$ edit IoU at $\sigma_{max}$"},
    "plausibility": {"x_label": "Plausibility: KID of the CFs",
                     "y_label": r"Edit amplification at $\sigma_{max}$", "y_reference": 1.0},
}


def e1_at_sigma_max(e1: pd.DataFrame) -> pd.DataFrame:
    """The E1 rows of the largest noise level of the task."""
    return e1[np.isclose(e1["sigma"], e1["sigma"].max())]


def proximity_points(e1: pd.DataFrame, kid: pd.DataFrame) -> list:
    rows = []
    for method, group in e1_at_sigma_max(e1).groupby("method"):
        x, x_lo, x_hi = bootstrap_interval(group["edit_l1"])
        y, y_lo, y_hi = bootstrap_interval(1 - group["edit_iou"])
        rows.append(dict(method=method, x=x, x_lo=x_lo, x_hi=x_hi, y=y, y_lo=y_lo, y_hi=y_hi))
    return rows


def plausibility_points(e1: pd.DataFrame, kid: pd.DataFrame) -> list:
    kid = kid[kid["inputs"] == "clean"].set_index("method")
    rows = []
    for method, group in e1_at_sigma_max(e1).groupby("method"):
        if method not in kid.index:
            print(f"[plot] {method}: no KID of the clean CFs; run scripts/evaluate_kid.py")
            continue
        y, y_lo, y_hi = bootstrap_interval(group["edit_amplification"], np.median)
        k = kid.loc[method]
        rows.append(dict(method=method, x=k["kid"], x_lo=k["kid_lo"], x_hi=k["kid_hi"], y=y, y_lo=y_lo, y_hi=y_hi))
    return rows


POINTS = {"proximity": proximity_points, "plausibility": plausibility_points}
NEEDED = {"proximity": ["edit_l1", "edit_iou"], "plausibility": ["edit_amplification"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--figures", nargs="+", choices=sorted(FIGURES), default=list(FIGURES))
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--methods", nargs="+", default=None, help="default: every method in E1")
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    args = ap.parse_args()

    out_dir = Path(args.outputs_root) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for figure in args.figures:
        points = []
        for task in args.tasks:
            ctx = load_task(task, args.outputs_root, args.data_root)
            folder = metrics_dir(ctx.outputs_root, ctx.dataset, ctx.name)
            if not (folder / "e1_per_image.csv").exists():
                print(f"[plot] {task}: no e1_per_image.csv; run scripts/evaluate_input_changes.py")
                continue
            e1 = pd.read_csv(folder / "e1_per_image.csv")
            missing = [c for c in NEEDED[figure] if c not in e1.columns]
            if missing:
                print(f"[plot] {task}: E1 has no {missing}; re-run scripts/evaluate_input_changes.py")
                continue
            if args.methods:
                e1 = e1[e1["method"].isin(args.methods)]
            kid = pd.read_csv(folder / "kid.csv") if (folder / "kid.csv").exists() else \
                pd.DataFrame(columns=["method", "inputs"])
            for row in POINTS[figure](e1, kid):
                if np.isnan([row["x"], row["y"]]).any():  # e.g. E1 rows from before a metric existed
                    print(f"[plot] {task}, {row['method']}: no values for {figure}; re-run its E1 / KID")
                    continue
                points.append(dict(task=task, sigma=e1["sigma"].max(), **row))
        if not points:
            print(f"[plot] {figure}: nothing to plot")
            continue

        table = pd.DataFrame(points)
        fig = pareto_panels(table, x_better="low", y_better="low",
                            tasks=[t for t in args.tasks if t in set(table["task"])], **FIGURES[figure])
        for suffix in ("pdf", "png"):
            fig.savefig(out_dir / f"tradeoff_{figure}.{suffix}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        table.to_csv(out_dir / f"tradeoff_{figure}.csv", index=False)
        print(f"[plot] wrote {out_dir / f'tradeoff_{figure}'}.pdf, .png and .csv")


if __name__ == "__main__":
    main()
