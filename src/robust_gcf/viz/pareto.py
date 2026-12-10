"""Trade-off panels: one panel per task, one point per CF method (estimate with 95% interval
bars), the region dominated by the Pareto frontier shaded, the best corner marked.

Input: a long table with one row per (task, method) and columns
    task, method, x, x_lo, x_hi, y, y_lo, y_hi
`method` is the folder name in cf_methods/ (hvae, revise, ...): its color and marker are fixed
in METHOD_STYLE, so a method looks the same in every figure whatever its rank.
"""
from __future__ import annotations

from typing import Callable, Dict, Literal, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

Better = Literal["low", "high"]

# method -> (display name, color, marker); markers are a second, color-independent cue
METHOD_STYLE: Dict[str, Tuple[str, str, str]] = {
    "revise": ("REVISE", "#257de0", "o"),
    "hvae": ("HVAE", "#f47230", "s"),
    "gcd": ("GCD", "#00b894", "^"),
    "dime": ("DiME", "#f2a600", "D"),
    "coin": ("COIN", "#ee7fac", "v"),
}
TASK_TITLES = {"celeba_smiling": "CelebA Smiling", "celeba_young": "CelebA Young",
               "chestmnist_effusion": "ChestMNIST Effusion"}
SHADE, INK, MUTED, BEST = "#d9d9d9", "#333333", "#8a8f98", "#c0392b"


def bootstrap_interval(values, statistic: Callable = np.mean, n_bootstrap: int = 1000,
                       seed: int = 0) -> Tuple[float, float, float]:
    """(statistic, 2.5 and 97.5 percentiles over bootstrap resamples) of `values`; NaNs dropped."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    samples = [statistic(values[rng.integers(0, len(values), len(values))]) for _ in range(n_bootstrap)]
    return float(statistic(values)), *np.percentile(samples, [2.5, 97.5])


def style(method: str) -> Tuple[str, str, str]:
    return METHOD_STYLE.get(method, (method, MUTED, "o"))


def pareto_mask(xs: np.ndarray, ys: np.ndarray, x_better: Better, y_better: Better) -> np.ndarray:
    """True for points not dominated by any other point."""
    a = np.asarray(xs, float) * (1 if x_better == "low" else -1)  # both: lower is better
    b = np.asarray(ys, float) * (1 if y_better == "low" else -1)
    return np.array([not ((a <= a[i]) & (b <= b[i]) & ((a < a[i]) | (b < b[i]))).any()
                     for i in range(len(a))])


def _shade_dominated(ax, xs, ys, x_better: Better, y_better: Better, xlim, ylim) -> None:
    """Shade the region dominated by the frontier points (xs, ys) as one staircase polygon."""
    sx, sy = (1 if x_better == "low" else -1), (1 if y_better == "low" else -1)
    points = sorted(zip(sx * np.asarray(xs, float), sy * np.asarray(ys, float)))
    x_far, y_far = max(sx * xlim[0], sx * xlim[1]), max(sy * ylim[0], sy * ylim[1])
    polygon = [(points[0][0], y_far)]
    for k, (x0, y0) in enumerate(points):
        x_next = points[k + 1][0] if k + 1 < len(points) else x_far
        polygon += [(x0, y0), (x_next, y0)]
    polygon.append((x_far, y_far))
    px, py = zip(*[(sx * a, sy * b) for a, b in polygon])
    ax.fill(px, py, color=SHADE, alpha=0.6, lw=0, zorder=0)


def _best_corner(ax, x_better: Better, y_better: Better) -> None:
    left, low = x_better == "low", y_better == "low"
    ax.text(0.02 if left else 0.98, 0.03 if low else 0.97,
            "best " + ("←" if left else "→") + ("↓" if low else "↑"), transform=ax.transAxes,
            ha="left" if left else "right", va="bottom" if low else "top",
            fontsize=8, fontweight="bold", color=BEST)


def pareto_panels(df: pd.DataFrame, x_label: str, y_label: str, x_better: Better = "low",
                  y_better: Better = "low", tasks: Optional[Sequence[str]] = None,
                  panel_titles: Optional[Dict[str, str]] = None,
                  panel_size: Tuple[float, float] = (2.6, 2.3), pad: float = 0.12,
                  pad_best: float = 0.3, y_reference: Optional[float] = None) -> plt.Figure:
    """`pad` and `pad_best`: margins around the data as a share of its span; the larger one on
    the sides of the best corner leaves room for its label. `y_reference`: a dashed horizontal
    line (e.g. 1 for a ratio), kept in view."""
    tasks = list(tasks or dict.fromkeys(df["task"]))
    titles = {**TASK_TITLES, **(panel_titles or {})}
    fig, axes = plt.subplots(1, len(tasks), figsize=(panel_size[0] * len(tasks), panel_size[1]),
                             squeeze=False)
    for ax, task in zip(axes[0], tasks):
        d = df[df["task"] == task].reset_index(drop=True)
        lo_x, hi_x, lo_y, hi_y = d["x_lo"].min(), d["x_hi"].max(), d["y_lo"].min(), d["y_hi"].max()
        if y_reference is not None:
            lo_y, hi_y = min(lo_y, y_reference), max(hi_y, y_reference)
            ax.axhline(y_reference, color=MUTED, lw=0.8, ls="--", zorder=1)
        span_x, span_y = (hi_x - lo_x) or 1.0, (hi_y - lo_y) or 1.0
        left_pad, right_pad = (pad_best, pad) if x_better == "low" else (pad, pad_best)
        low_pad, high_pad = (pad_best, pad) if y_better == "low" else (pad, pad_best)
        xlim = (lo_x - left_pad * span_x, hi_x + right_pad * span_x)
        ylim = (lo_y - low_pad * span_y, hi_y + high_pad * span_y)

        front = pareto_mask(d["x"], d["y"], x_better, y_better)
        _shade_dominated(ax, d.loc[front, "x"], d.loc[front, "y"], x_better, y_better, xlim, ylim)
        for r in d.itertuples():
            _, color, marker = style(r.method)
            ax.errorbar(r.x, r.y, xerr=[[r.x - r.x_lo], [r.x_hi - r.x]], yerr=[[r.y - r.y_lo], [r.y_hi - r.y]],
                        fmt=marker, ms=7, color=color, ecolor=color, elinewidth=1.2, capsize=0,
                        mec="white", mew=1.2, zorder=3)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(titles.get(task, task), fontsize=10, color=INK)
        ax.set_xlabel(x_label, fontsize=8, color=INK)
        ax.grid(color="#eeeeee", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(labelsize=7, colors=INK)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        _best_corner(ax, x_better, y_better)
    axes[0][0].set_ylabel(y_label, fontsize=8, color=INK)

    # one legend for the figure, in METHOD_STYLE order
    present = set(df["method"])
    methods = [m for m in METHOD_STYLE if m in present] + sorted(present - set(METHOD_STYLE))
    handles = [plt.Line2D([], [], ls="", marker=style(m)[2], ms=7, color=style(m)[1], mec="white", mew=1.2)
               for m in methods]
    fig.legend(handles, [style(m)[0] for m in methods], loc="lower center", ncol=len(methods),
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    return fig
