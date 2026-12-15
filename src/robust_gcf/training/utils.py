"""Helpers shared by the training entry points.

  choose_threshold    decision threshold on the validation set (numpy only); positive iff p >= t
  trainer_precision   Lightning precision string from the `train.precision` setting
  check_resume_settings   refuse to resume a run with other settings than it was started with
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

SETTINGS_FILE = "run_settings.json"

METHODS = ("fixed", "youden", "f1")


def choose_threshold(proba, labels, method: str = "youden", fixed: float = 0.5) -> float:
    if method == "fixed":
        return float(fixed)
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    p = np.asarray(proba, dtype=np.float64).ravel()
    y = np.asarray(labels).astype(bool).ravel()
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("need both classes to choose a threshold")
    order = np.argsort(-p, kind="mergesort")
    p, y = p[order], y[order]
    tp, fp = np.cumsum(y), np.cumsum(~y)
    last_of_tie = np.r_[p[1:] != p[:-1], True]  # threshold = each distinct score
    tp, fp, thr = tp[last_of_tie], fp[last_of_tie], p[last_of_tie]
    tpr, fpr = tp / n_pos, fp / n_neg
    if method == "youden":
        score = tpr - fpr
    else:
        prec = tp / (tp + fp)
        score = 2 * prec * tpr / np.maximum(prec + tpr, 1e-12)
    return float(thr[int(np.argmax(score))])


def trainer_precision(precision: str, accelerator: str = "auto", prefer_bf16: bool = False) -> str:
    """Resolve `train.precision`. Anything but "auto" is returned unchanged.

    auto: mixed precision on CUDA, "32-true" otherwise. On CUDA, "16-mixed" by default;
    with `prefer_bf16`, "bf16-mixed" where the GPU supports it (no loss scaling, safer for GAN
    training). Classifiers keep "16-mixed", so E2 variants match M0.
    """
    if precision != "auto":
        return str(precision)
    import torch

    if torch.cuda.is_available() and accelerator in ("auto", "gpu", "cuda"):
        return "bf16-mixed" if prefer_bf16 and torch.cuda.is_bf16_supported() else "16-mixed"
    return "32-true"


def flatten(settings: dict, prefix: str = "") -> dict:
    """{"train": {"lr": 1}} -> {"train.lr": 1}."""
    flat = {}
    for key, value in settings.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def check_resume_settings(out: Path, settings: dict, resuming: bool, ignore: Iterable[str] = ()) -> None:
    """Save a run's settings in `out`/run_settings.json; when resuming, first check they are unchanged.

    A resumed run that trains with other data or losses than before (say, without class balancing)
    is a different experiment mixed into one model. `ignore` names settings that may change on resume,
    such as the number of epochs or workers; a name also covers the settings nested under it ("paths").
    To resume with other settings on purpose, delete run_settings.json.
    """
    path = Path(out) / SETTINGS_FILE
    current = json.loads(json.dumps(flatten(settings), default=str))  # as they read back from the file
    if resuming and path.is_file():
        before = json.loads(path.read_text(encoding="utf-8"))
        ignored = tuple(ignore)
        changed = sorted(key for key in set(before) | set(current)
                         if not any(key == name or key.startswith(name + ".") for name in ignored)
                         and before.get(key) != current.get(key))
        if changed:
            lines = "\n".join(f"  {key}: {before.get(key)!r} -> {current.get(key)!r}" for key in changed)
            raise ValueError(f"cannot resume {out} with other settings than it was started with:\n{lines}\n"
                             f"use the earlier settings, or delete {path} to resume with these on purpose")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=2, sort_keys=True), encoding="utf-8")
