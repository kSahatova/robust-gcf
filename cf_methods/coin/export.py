"""Write COIN's model.pt + config.json from a Lightning checkpoint of an unfinished training run.
Run from the repository root:

    python -m cf_methods.coin.export --task chestmnist_effusion                  # lightning/last.ckpt
    python -m cf_methods.coin.export --task chestmnist_effusion --checkpoint epoch004

train.py writes model.pt only when every epoch has run; this exports the explainer of any
checkpoint in outputs/coin/{target}/{variant}/lightning/ so the wrapper can load it. The config
records the checkpoint, its epoch, the training hyperparameters and that epoch's validation metrics
(from logs/metrics.csv). Pass the same --model settings as for training, if any were given.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from cf_methods.coin.model import MODEL_FILE, build_explainer, coin_dir, save_coin
from cf_methods.coin.train import parse_setting
from robust_gcf.core.task import load_task


def checkpoint_path(lightning_dir: Path, checkpoint: str) -> Path:
    """A checkpoint given as a path, or as a name in lightning/ ("last", "epoch004")."""
    path = Path(checkpoint)
    if path.is_file():
        return path
    path = lightning_dir / (checkpoint if checkpoint.endswith(".ckpt") else f"{checkpoint}.ckpt")
    if not path.is_file():
        found = sorted(p.stem for p in lightning_dir.glob("*.ckpt"))
        raise FileNotFoundError(f"{path} does not exist; checkpoints there: {found}")
    return path


def validation_metrics(metrics_csv: Path, epoch: int) -> dict:
    """The val/* values logged at the end of `epoch` (0-based), without the prefix."""
    if not metrics_csv.is_file():
        return {}
    with open(metrics_csv, newline="") as f:
        for row in csv.DictReader(f):
            if int(row["epoch"]) == epoch and row.get("val/cf_success"):
                return {k[len("val/"):]: float(v) for k, v in row.items() if k.startswith("val/") and v}
    return {}


def export(args) -> Path:
    ctx = load_task(args.task, args.outputs_root, variant=args.variant)
    out = coin_dir(ctx)
    if (out / MODEL_FILE).exists() and not args.overwrite:
        raise FileExistsError(f"{out / MODEL_FILE} exists; pass --overwrite to replace it")
    path = checkpoint_path(out / "lightning", args.checkpoint)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = {k[len("explainer."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("explainer.")}

    n_channels = int(state["stem.0.weight"].shape[1])
    explainer = build_explainer(n_channels, **dict(args.model))
    explainer.load_state_dict(state)  # strict: fails if --model differs from training
    epoch = int(ckpt["epoch"])
    save_coin(explainer, out, extra={
        "task": ctx.name, "variant": ctx.variant, "exported_from": path.name,
        "epochs_run": epoch + 1, "global_step": int(ckpt["global_step"]),
        "training": dict(ckpt.get("hyper_parameters", {})),
        "val": validation_metrics(out / "logs" / "metrics.csv", epoch),
        "n_params": sum(p.numel() for p in explainer.parameters())})
    print(f"exported {path.name} (epoch {epoch + 1}) to {out / MODEL_FILE}")
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--variant", default="m0")
    ap.add_argument("--checkpoint", default="last", help="name in lightning/ (last, epoch004) or a path")
    ap.add_argument("--model", nargs="*", type=parse_setting, default=[],
                    help="the network settings used for training, as KEY=VALUE")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--outputs-root", default="outputs")
    return ap.parse_args(argv)


if __name__ == "__main__":
    export(parse_args())
