"""Train COIN over a grid of loss weights for one task, then compare the runs. Run from the repository root:

    python -m cf_methods.coin.sweep --task celeba_smiling --lambda-kl 2 --lambda-rec 1 2
    python -m cf_methods.coin.sweep --task celeba_smiling --lambda-kl 2 --lambda-rec 1 2 --summary-only

Each setting trains into outputs/coin_sweep/{task}/{variant}/kl{K}_rec{R}/, so the sweep never touches the
COIN model in outputs/coin/. A finished run (with model.pt) is skipped and an interrupted one resumes from
its last checkpoint, so rerunning the same command continues the sweep. Any other option is passed on to
cf_methods.coin.train (e.g. --num-workers 2).

Summary: for each run, the epoch with the smallest val cf_l1 among those with val cf_success >= --min-success,
written to summary.csv in the sweep folder.
"""
import argparse
import csv
from pathlib import Path

from cf_methods.coin import train as coin_train


def run_name(lambda_kl, lambda_rec):
    return f"kl{lambda_kl:g}_rec{lambda_rec:g}"


def best_epoch(run_dir, min_success):
    """The val row with the smallest cf_l1 among those reaching min_success (or None), and the epochs run."""
    with open(run_dir / "logs" / "metrics.csv", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row.get("val/cf_success")]
    if (run_dir / coin_train.MODEL_FILE).exists():
        rows = rows[:-1]  # a finished run's last row is the final validation, a repeat of the last epoch
    n_epochs = len(rows)
    valid = [row for row in rows if float(row["val/cf_success"]) >= min_success]
    if not valid:
        return None, n_epochs
    return min(valid, key=lambda row: float(row["val/cf_l1"])), n_epochs


def summarize(sweep_dir, min_success):
    summary = []
    for run_dir in sorted(p for p in sweep_dir.iterdir() if (p / "logs" / "metrics.csv").is_file()):
        best, n_epochs = best_epoch(run_dir, min_success)
        entry = {"run": run_dir.name, "epochs": n_epochs, "finished": (run_dir / coin_train.MODEL_FILE).exists()}
        if best is not None:
            entry.update({"best_epoch": int(best["epoch"]) + 1,
                          "cf_success": float(best["val/cf_success"]),
                          "cf_l1": float(best["val/cf_l1"]),
                          "identity_l1": float(best["val/identity_l1"])})
        summary.append(entry)

    fields = ["run", "epochs", "finished", "best_epoch", "cf_success", "cf_l1", "identity_l1"]
    with open(sweep_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)

    print(f"\nbest epoch per run (smallest cf_l1 with cf_success >= {min_success}):")
    for entry in summary:
        if "best_epoch" in entry:
            print(f"  {entry['run']:<16} epoch {entry['best_epoch']} of {entry['epochs']}: "
                  f"cf_success {entry['cf_success']:.4f}, cf_l1 {entry['cf_l1']:.4f}, "
                  f"identity_l1 {entry['identity_l1']:.4f}")
        else:
            print(f"  {entry['run']:<16} no epoch reaches cf_success {min_success} ({entry['epochs']} epochs)")
    print(f"saved {sweep_dir / 'summary.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--variant", default="m0")
    parser.add_argument("--lambda-kl", type=float, nargs="+", required=True)
    parser.add_argument("--lambda-rec", type=float, nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-success", type=float, default=0.99)
    parser.add_argument("--sweep-root", default="outputs/coin_sweep")
    parser.add_argument("--summary-only", action="store_true", help="only compare the runs that exist")
    args, train_args = parser.parse_known_args()

    sweep_dir = Path(args.sweep_root) / args.task / args.variant
    if not args.summary_only:
        for lambda_kl in args.lambda_kl:
            for lambda_rec in args.lambda_rec:
                out = sweep_dir / run_name(lambda_kl, lambda_rec)
                if (out / coin_train.MODEL_FILE).exists():
                    print(f"skip {out.name}: already trained")
                    continue
                print(f"train {out.name}")
                coin_train.main(["--task", args.task, "--variant", args.variant,
                                 "--lambda-kl", str(lambda_kl), "--lambda-rec", str(lambda_rec),
                                 "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                                 "--out-dir", str(out), "--resume", *train_args])
    summarize(sweep_dir, args.min_success)


if __name__ == "__main__":
    main()
