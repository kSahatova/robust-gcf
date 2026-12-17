"""Train DiME's DDPM on a dataset that has no released one (ChestMNIST). Run from the repository root:

    python -m cf_methods.dime.train_ddpm --task chestmnist_effusion
    python -m cf_methods.dime.train_ddpm --task chestmnist_effusion --max-steps 200000 --resume

The DDPM is unconditional; --task picks the cache, the label to balance (--balanced) and where the
weights go, so each task (and classifier variant, as for COIN and HVAE) has its own copy.

Model: DiME's CelebA architecture (`MODEL_FLAGS` in ddpm.py: 128 px, 128 channels, attention at
32, 16 and 8 px, 500 linear-schedule steps, learned variances) with as many input channels as the
cache (1 for ChestMNIST). Training follows guided-diffusion's `image_train.py`, which DiME used:
uniform timesteps, its hybrid loss (noise MSE + variational bound, from `training_losses`), AdamW
with lr 1e-4 and no weight decay, an EMA of the weights with rate 0.9999. No augmentation (a flip
would mirror the chest anatomy). Data, as for COIN:
    default      every train image of the cache, in its natural class balance;
    --balanced   the task's labelled train images, drawn class-balanced by its label (seeded weighted
                 sampler, with replacement), so the DDPM sees as many positives (e.g. effusions,
                 17.9% of the labelled ChestMNIST train images) as negatives. The DDPM then depends
                 on the task: run_settings.json records which.

Output: the run in outputs/dime/{dataset}/
    checkpoint.pt         model, EMA, optimizer and step (continue with --resume)
    run_settings.json     settings of the run (a resumed run must use the same ones)
    metrics.csv           step, mean loss, mse and vb over the last --log-every steps
    samples/stepNNNNNNN.png  EMA samples (DDPM, respaced to --sample-steps)
    train.log             the stages of every run (appended)
and the weights DiME uses in outputs/dime/{task}/{variant}/
    ddpm.pt               the EMA weights at --max-steps, or those --export takes from checkpoint.pt
    config.json           which weights (ema or model), the step and the run they come from
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import time
from itertools import count
from pathlib import Path

import torch
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from cf_methods.dime.ddpm import MODEL_FLAGS, build_ddpm, trained_dir
from robust_gcf.core.logs import minutes, setup_logging
from robust_gcf.core.task import load_task, pick_device
from robust_gcf.training.lit_datamodule import BinaryTargetDataModule, ImageDataModule
from robust_gcf.training.utils import check_resume_settings

log = logging.getLogger(__name__)
# settings that may change when resuming: the run's length and where and how it runs
RESUMABLE = ("max_steps", "resume", "overwrite", "export", "variant", "num_workers", "device", "outputs_root", "out_dir",
             "data_root", "log_every", "save_every", "sample_every", "n_samples", "sample_steps", "no_progress")


def training_step(model, diffusion, x: torch.Tensor, precision: torch.dtype | None = None) -> dict:
    """Loss terms (batch means) of one batch of [-1, 1] images at uniformly drawn timesteps."""
    t = torch.randint(0, diffusion.num_timesteps, (len(x),), device=x.device)
    with torch.autocast(x.device.type, dtype=precision, enabled=precision is not None):
        terms = diffusion.training_losses(model, x, t)
    return {k: terms[k].float().mean() for k in ("loss", "mse", "vb") if k in terms}


@torch.no_grad()
def update_ema(ema: torch.nn.Module, model: torch.nn.Module, rate: float) -> None:
    for e, p in zip(ema.parameters(), model.parameters()):
        e.mul_(rate).add_(p.detach(), alpha=1 - rate)


@torch.no_grad()
def save_samples(ema, n_channels: int, args, step: int, out: Path, device) -> None:
    from torchvision.utils import save_image

    _, sampler = build_ddpm(n_channels, timestep_respacing=str(args.sample_steps))
    shape = (args.n_samples, n_channels, MODEL_FLAGS["image_size"], MODEL_FLAGS["image_size"])
    images = sampler.p_sample_loop(ema, shape, clip_denoised=True, device=device)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    save_image((images + 1) / 2, out / "samples" / f"step{step:07d}.png", nrow=8)


def batches(loader):
    """The train loader's images in [-1, 1], epoch after epoch."""
    for _ in count():
        for batch in loader:
            yield batch["image"] * 2 - 1  # the cache's [0, 1] -> [-1, 1]


def save_weights(state_dict: dict, final: Path, info: dict) -> Path:
    """The weights DiME loads (`final`, ddpm.pt) and, next to them, config.json saying where they come from."""
    final.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, final)
    (final.parent / "config.json").write_text(json.dumps(info, indent=2))
    return final


def export_weights(checkpoint: Path, final: Path, which: str = "ema", overwrite: bool = False,
                   info: dict | None = None) -> Path:
    """Write the `which` weights ("ema" or "model") of a training checkpoint where the wrapper reads them,
    e.g. to use a run stopped before --max-steps. Early in training (tens of thousands of steps) the EMA
    still holds much of the random initialization (0.9999^20000 = 13.5%), so "model" can be the better choice."""
    if not checkpoint.exists():
        raise FileNotFoundError(f"{checkpoint} does not exist")
    if final.exists() and not overwrite:
        raise FileExistsError(f"{final} exists; pass --overwrite to replace it")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    save_weights(state[which], final, {**(info or {}), "weights": which, "step": state["step"],
                                       "checkpoint": checkpoint.as_posix()})
    print(f"{which} weights at step {state['step']} of {checkpoint} saved to {final}")
    return final


def train(args) -> Path:
    # the cache (and crop) M0 and the CFs use
    ctx = load_task(args.task, args.outputs_root, args.data_root, variant=args.variant)
    if args.out_dir:  # a trial run keeps everything, the weights included, in its own folder
        out = Path(args.out_dir)
        final = out / "ddpm.pt"
    else:
        out = Path(args.outputs_root) / "dime" / ctx.dataset
        final = trained_dir(ctx) / "ddpm.pt"
    info = {"task": ctx.name, "variant": ctx.variant, "run": out.as_posix()}  # settings: the run's run_settings.json
    if args.export:
        return export_weights(out / "checkpoint.pt", final, args.export, args.overwrite, info)
    if final.exists() and not (args.overwrite or args.resume):
        raise FileExistsError(f"{final} exists; pass --resume to train it further or --overwrite to restart")
    checkpoint = out / "checkpoint.pt"
    resuming = args.resume and checkpoint.exists()
    if checkpoint.exists() and not args.resume and not args.overwrite:
        raise FileExistsError(f"{checkpoint} exists; pass --resume to continue it or --overwrite to restart")
    setup_logging(out / "train.log")
    started = time.perf_counter()
    check_resume_settings(out, vars(args), resuming, ignore=RESUMABLE)
    log.info(f"{ctx.dataset}: DiME DDPM training" + (f", resumed from {checkpoint}" if resuming else ""))
    log.info(f"settings: {vars(args)}")
    torch.manual_seed(args.seed)

    device = pick_device(args.device)
    cache = ctx.cache()
    n_channels = int(cache.manifest.channels)
    if int(cache.manifest.resolution) != MODEL_FLAGS["image_size"]:
        raise ValueError(f"cache is {cache.manifest.resolution} px, the DDPM {MODEL_FLAGS['image_size']} px")
    model, diffusion = build_ddpm(n_channels)
    model.to(device).train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    step = 0
    if resuming:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model"]), ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
    precision = torch.bfloat16 if args.bf16 and device.type == "cuda" else None

    loader_settings = dict(batch_size=args.batch_size, num_workers=args.num_workers, augment=False,
                           pin_memory=device.type == "cuda")
    if args.balanced:
        data = BinaryTargetDataModule(cache.path, ctx.target, balance="sampler", sampler_seed=args.seed,
                                      **loader_settings)
        n_neg, n_pos = data.train_counts()
        log.info(f"class-balanced by {ctx.name}: {n_pos} positive and {n_neg} negative labelled train images")
    else:
        data = ImageDataModule(cache.path, **loader_settings)
    data.setup()
    loader = data.train_dataloader()
    log.info(f"cache {cache.path}: {len(data.datasets['train'])} train images "
             f"({'class-balanced' if args.balanced else 'natural balance'}), {n_channels} channel(s); "
             f"UNet {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters; device {device}, "
             f"{'bf16 autocast' if precision else 'fp32'}; step {step} of {args.max_steps}")

    metrics_file = out / "metrics.csv"
    new_file = not (resuming and metrics_file.exists())  # a restarted run starts a new file
    window, window_started = [], time.perf_counter()
    # logging_redirect_tqdm: log lines print above the bar instead of breaking it
    with metrics_file.open("w" if new_file else "a", newline="") as f, logging_redirect_tqdm(), \
            tqdm(total=args.max_steps, initial=step, unit="step", desc="DDPM", dynamic_ncols=True,
                 disable=args.no_progress) as bar:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["step", "loss", "mse", "vb"])
        for x in batches(loader):
            if step >= args.max_steps:
                break
            losses = training_step(model, diffusion, x.to(device, non_blocking=True), precision)
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            optimizer.step()
            update_ema(ema, model, args.ema_rate)
            step += 1
            window.append({k: v.item() for k, v in losses.items()})
            bar.update()
            bar.set_postfix(loss=f"{window[-1]['loss']:.4f}", refresh=False)

            if step % args.log_every == 0:
                mean = {k: sum(w[k] for w in window) / len(window) for k in window[0]}
                writer.writerow([step] + [f"{mean.get(k, float('nan')):.6g}" for k in ("loss", "mse", "vb")])
                f.flush()
                speed = len(window) / (time.perf_counter() - window_started)
                log.info(f"step {step}: loss {mean['loss']:.4f} (mse {mean.get('mse', float('nan')):.4f}), "
                         f"{speed:.2f} steps/s, about {(args.max_steps - step) / speed / 3600:.1f} h left")
                window, window_started = [], time.perf_counter()
            if step % args.save_every == 0 or step == args.max_steps:
                torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                            "optimizer": optimizer.state_dict(), "step": step}, checkpoint)
            if args.sample_every and step % args.sample_every == 0:
                save_samples(ema, n_channels, args, step, out, device)

    save_weights(ema.state_dict(), final,
                 {**info, "weights": "ema", "step": step, "checkpoint": checkpoint.as_posix()})
    log.info(f"done in {minutes(started)} at step {step}: EMA weights saved to {final}")
    return final


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="chestmnist_effusion", help="any task of the dataset (picks the cache)")
    ap.add_argument("--variant", default="m0", help="classifier variant: the weights go to dime/{task}/{variant}")
    ap.add_argument("--max-steps", type=int, default=100_000, help="optimizer steps in total (resume adds up)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4, help="guided-diffusion's default")
    ap.add_argument("--ema-rate", type=float, default=0.9999, help="guided-diffusion's default")
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast on CUDA (guided-diffusion: fp16)")
    ap.add_argument("--balanced", action="store_true",
                    help="draw the task's labelled train images class-balanced (default: natural distribution)")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=5_000)
    ap.add_argument("--sample-every", type=int, default=10_000, help="0: no samples")
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--sample-steps", type=int, default=100, help="respaced DDPM steps of the samples")
    ap.add_argument("--no-progress", action="store_true", help="no progress bar (e.g. output to a file)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", action="store_true", help="continue from checkpoint.pt")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--export", choices=["ema", "model"], default=None,
                    help="no training: write these weights of checkpoint.pt where DiME reads them")
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--out-dir", default=None,
                    help="folder for a trial run, weights included (default outputs/dime/{dataset})")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    return ap.parse_args(argv)


def main(argv=None) -> Path:
    return train(parse_args(argv))


if __name__ == "__main__":
    main()
