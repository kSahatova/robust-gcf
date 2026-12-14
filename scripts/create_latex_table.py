"""Write the results of one experiment over several tasks as a LaTeX table (booktabs).

--experiment input          E1, input robustness. Reads outputs/metrics/{dataset}/{task}/e1_summary.csv
                            (scripts/evaluate_input_changes.py). Rows: task, noise level sigma, method.
                            Columns: CF L1, SSIM, sensitivity, sensitivity of the reconstructions
                            (baseline), edit amplification (their ratio, per image), change-map
                            cosine, soft IoU of the change maps (no LPIPS). Sensitivities and edit amplification are
                            medians over images (heavy-tailed); the others are means.
--experiment model_changes  E2, model robustness. Reads outputs/metrics/{dataset}/{task}/e2_by_change.csv
                            (scripts/evaluate_model_changes.py), CFs of the clean inputs. Rows: task,
                            kind of change (seed, subsample), method. Columns: validity (mean ± std over
                            the instances), lowest validity, invalidation rate, number of models.

Examples (from the repository root):
    python scripts/create_latex_table.py --experiment input
    python scripts/create_latex_table.py --experiment model_changes --tasks celeba_smiling chestmnist_effusion

Output: outputs/tables/{input,model_changes}.tex (needs \\usepackage{booktabs, multirow}).
"""
import argparse
from pathlib import Path

import pandas as pd

from robust_gcf.core.paths import metrics_dir
from robust_gcf.core.task import load_task

TASKS = ["celeba_smiling", "celeba_young", "chestmnist_effusion"]
TASK_NAMES = {"celeba_smiling": "Smiling", "celeba_young": "Young", "chestmnist_effusion": "Effusion"}
METHOD_NAMES = {"hvae": "HVAE", "revise": "REVISE", "gcd": "GCD", "dime": "DiME", "coin": "COIN"}
CHANGE_NAMES = {"seed": "Seed", "subsample0.8": r"Subsample 80\%", "weight_noise": "Weight noise"}


def number(value: float, fmt: str) -> str:
    """`value` formatted, or an en dash when missing (NaN)."""
    return "--" if pd.isna(value) else fmt.format(value)


def change_order(change: str):
    """Known kinds of change first, in CHANGE_NAMES order, then the rest alphabetically."""
    names = list(CHANGE_NAMES)
    return (names.index(change), "") if change in names else (len(names), change)


# Per experiment: input file, the column that groups rows within a task, and the value columns
# as (header, cell function of a row).
EXPERIMENTS = {
    "input": {
        "file": "e1_summary.csv", "label": "tab:e1",
        "group": "sigma", "group_header": r"$\sigma$", "group_cell": lambda sigma: f"{sigma:g}",
        "group_key": float,
        "columns": [
            (r"L1 $\downarrow$", lambda r: f"{r.cf_l1_mean:.4f}"),
            (r"SSIM $\uparrow$", lambda r: f"{r.cf_ssim_mean:.3f}"),
            (r"Sensitivity $\downarrow$", lambda r: number(r.sensitivity_l1_median, "{:.2f}")),
            (r"Sens.\ (rec.)", lambda r: number(getattr(r, "sensitivity_rec_l1_median", float("nan")), "{:.2f}")),
            (r"Edit ampl.\ $\downarrow$", lambda r: number(getattr(r, "edit_amplification_median", float("nan")), "{:.2f}")),
            (r"$\cos(\delta, \delta')$ $\uparrow$", lambda r: f"{r.delta_cosine_mean:.3f}"),
            (r"IoU$(\delta, \delta')$ $\uparrow$", lambda r: f"{r.edit_iou_mean:.3f}")],
        "caption": (r"E1, input robustness: CFs of clean and Gaussian-perturbed inputs ($\sigma$ per task). "
                    r"L1 and SSIM between the two CFs; sensitivity $= d(x_{cf}, x'_{cf}) / d(x, x')$ in L1 "
                    r"(median over images); sens.\ (rec.) the same for the method's reconstructions "
                    r"$\mathrm{rec}(x), \mathrm{rec}(x')$ with no edit, the baseline of its generative model; "
                    r"edit ampl.\ $= d(x_{cf}, x'_{cf}) / d(\mathrm{rec}(x), \mathrm{rec}(x'))$ (median), "
                    r"about 1 when the CF is as stable as its reconstruction, above 1 when the edit adds "
                    r"instability; "
                    r"$\cos(\delta, \delta')$ and the soft IoU "
                    r"$\sum \min(|\delta|, |\delta'|) / \sum \max(|\delta|, |\delta'|)$ over all pixels compare "
                    r"the change maps $\delta = x_{cf} - x$, $\delta' = x'_{cf} - x'$. "
                    r"Means over the paired images unless noted."),
    },
    "model_changes": {
        "file": "e2_by_change.csv", "label": "tab:e2", "inputs": "clean",
        "group": "change", "group_header": "Change", "group_cell": lambda c: CHANGE_NAMES.get(c, c),
        "group_key": change_order,
        "columns": [
            (r"Validity $\uparrow$", lambda r: f"{r.validity_mean:.3f} $\\pm$ {r.validity_std:.3f}"),
            (r"Min.\ validity $\uparrow$", lambda r: f"{r.validity_min:.3f}"),
            (r"Invalidation $\downarrow$", lambda r: f"{r.invalidation_rate_mean:.3f}"),
            (r"Models", lambda r: f"{int(r.n_instances)}")],
        "caption": (r"E2, model robustness: validity of the CFs made with $M_0$ under retrained classifiers, "
                    r"each at its own decision threshold. Mean $\pm$ std and minimum over the models of one "
                    r"kind of change; invalidation $= 1 -$ mean validity. Only CFs valid under $M_0$ whose "
                    r"factual the retrained model still calls positive are counted."),
    },
}


def build_table(summary: pd.DataFrame, experiment: str, tasks, methods=None) -> str:
    """LaTeX source of the table; `summary` holds the summary rows of all tasks plus a `task`
    column. Rows: tasks in the given order, groups (sigma or kind of change) in order, methods in
    `methods` order (default: METHOD_NAMES order)."""
    spec = EXPERIMENTS[experiment]
    columns, group = spec["columns"], spec["group"]
    order = list(methods or METHOD_NAMES)
    if "inputs" in spec:
        summary = summary[summary["inputs"] == spec["inputs"]]
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{ll l " + "r" * len(columns) + "}", r"\toprule",
             f"Task & {spec['group_header']} & Method & " + " & ".join(h for h, _ in columns) + r" \\",
             r"\midrule"]
    first_task = True
    for task in tasks:
        rows = summary[(summary["task"] == task) & summary["method"].isin(order)]
        if rows.empty:
            continue
        if not first_task:
            lines.append(r"\midrule")
        first_task = False
        rows = rows.assign(rank=rows["method"].map(order.index))
        groups = sorted(rows[group].unique(), key=spec["group_key"])
        first_group = True
        for value in groups:
            block = rows[rows[group] == value].sort_values("rank")
            if not first_group:
                lines.append(r"\cmidrule(l){2-" + str(3 + len(columns)) + "}")
            for i, row in enumerate(block.itertuples()):
                task_cell = (rf"\multirow{{{len(rows)}}}{{*}}{{{TASK_NAMES.get(task, task)}}}"
                             if first_group and i == 0 else "")
                group_cell = rf"\multirow{{{len(block)}}}{{*}}{{{spec['group_cell'](value)}}}" if i == 0 else ""
                cells = [cell(row) for _, cell in columns]
                lines.append(" & ".join([task_cell, group_cell, METHOD_NAMES.get(row.method, row.method)]
                                        + cells) + r" \\")
            first_group = False
    lines += [r"\bottomrule", r"\end{tabular}", r"\caption{" + spec["caption"] + "}",
              r"\label{" + spec["label"] + "}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS),
                    help="input (E1) or model_changes (E2)")
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--methods", nargs="+", default=None, help="default: hvae revise gcd dime, if present")
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    ap.add_argument("--out", default=None, help="default: {outputs-root}/tables/{experiment}.tex")
    args = ap.parse_args()

    spec, frames = EXPERIMENTS[args.experiment], []
    for task in args.tasks:
        ctx = load_task(task, args.outputs_root, args.data_root)
        path = metrics_dir(ctx.outputs_root, ctx.dataset, ctx.name) / spec["file"]
        if not path.exists():
            script = "evaluate_input_changes.py" if args.experiment == "input" else "evaluate_model_changes.py"
            print(f"[table] {task}: no {path}; run scripts/{script} first")
            continue
        frames.append(pd.read_csv(path).assign(task=task))
    if not frames:
        raise SystemExit(f"[table] no {args.experiment} results found")

    out = Path(args.out) if args.out else Path(args.outputs_root) / "tables" / f"{args.experiment}.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_table(pd.concat(frames, ignore_index=True), args.experiment, args.tasks, args.methods),
                   encoding="utf-8")
    print(f"[table] wrote {out}")


if __name__ == "__main__":
    main()
