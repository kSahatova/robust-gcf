"""Plot COIN training and validation metrics from a Lightning metrics.csv.

Usage:
    python scripts/plot_coin_metrics.py outputs/coin/chestmnist_effusion/m0
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

TRAIN_COLOR = "#257de0"
VAL_COLOR = "#f47230"
SMOOTH_WINDOW = 10

LOSSES = ["g_loss", "d_loss", "adv", "rec", "kl", "tv"]
VAL_ONLY = ["cf_success", "cf_l1", "identity_l1"]


def load_metrics(run_dir):
    df = pd.read_csv(Path(run_dir) / "logs" / "metrics.csv")
    val = df.dropna(subset=["val/g_loss"])
    train = df.dropna(subset=["train/g_loss"])
    # Place train rows by their epoch, not their step: a resumed run logs steps from a different count.
    rows_per_epoch = train.groupby("epoch").size().median()
    position_in_epoch = train.groupby("epoch").cumcount() + 1
    train = train.assign(x=train["epoch"] + position_in_epoch / rows_per_epoch)
    val = val.assign(x=val["epoch"] + 1)
    return train, val


def style_axis(ax, title):
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)


def plot_metrics(train, val, title):
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
    axes = axes.ravel()

    for ax, name in zip(axes, LOSSES):
        series = train[f"train/{name}"]
        ax.plot(train["x"], series, color=TRAIN_COLOR, alpha=0.2, linewidth=0.8)
        ax.plot(train["x"], series.rolling(SMOOTH_WINDOW, min_periods=1).mean(),
                color=TRAIN_COLOR, linewidth=2, label="train (smoothed)")
        ax.plot(val["x"], val[f"val/{name}"], color=VAL_COLOR, linewidth=2,
                marker="o", markersize=6, label="val")
        if name == "tv":
            ax.set_yscale("log")
        style_axis(ax, name)

    for ax, name in zip(axes[len(LOSSES):], VAL_ONLY):
        ax.plot(val["x"], val[f"val/{name}"], color=VAL_COLOR, linewidth=2,
                marker="o", markersize=6, label="val")
        if name == "cf_success":
            # Keep a fixed range so a single flipped sample does not look like a swing.
            ax.set_ylim(min(0.9, val[f"val/{name}"].min()), 1.005)
        style_axis(ax, f"val {name}")

    for ax in axes[-3:]:
        ax.set_xlabel("epoch", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="COIN run folder, e.g. outputs/coin/<task>/<variant>")
    parser.add_argument("--out", help="output image (default: <run_dir>/logs/metrics.png)")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    train, val = load_metrics(run_dir)
    title = f"COIN {run_dir.parent.name}/{run_dir.name}: {len(val)} epochs"
    fig = plot_metrics(train, val, title)
    out = Path(args.out) if args.out else run_dir / "logs" / "metrics.png"
    fig.savefig(out, dpi=130)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
