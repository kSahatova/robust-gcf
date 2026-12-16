"""Train COIN, the counterfactual-inpainting GAN, against M0 for one task. Run from the repository root:

    python -m cf_methods.coin.train --task chestmnist_effusion
    python -m cf_methods.coin.train --task celeba_smiling --epochs 10
    python -m cf_methods.coin.train --task chestmnist_effusion --balanced

The recipe is upstream's v2 (configs/counterfactual/cf_inpainting_v2.yaml, trainer
CounterfactualInpaintingV2Trainer). For each batch x in [-1, 1], with p = M0's p(positive) and
c = 1 where p >= 0.5 (inpaint), else 0 (identity):

    x_cf = I_f(x, c)
    generator loss (every 5th batch):
        BCE(D(x_cf, 0), real)                         adversarial: x_cf should look like a real negative
      + 5    * KL(p_desired || M0(x_cf))              p_desired = 1e-6 where c = 1, else p
      + 1    * (|x - x_cf|_1 + |x_cf - I_f(x_cf, 0)|_1)   reconstruction, with the cyclic term
      + 0.05 * TV(|x - x_cf| in 0..255)               total variation of the change map
    discriminator loss (every batch):
        (BCE(D(x, c), real) + BCE(D(x_cf, 0), fake)) / 2

Adam (lr 2e-4, betas (0, 0.999)) for both; upstream keeps the lr constant, --lr-decay g gives
lr * g^epoch instead (set at the start of each epoch from the current settings, so a resumed run
gets the lr of its epoch, and --lr and --lr-decay may change on resume). No augmentation, every train image of the task's cache
in its natural class balance (labels are not used; M0's predictions are). With --balanced, the
task's labelled train images are drawn class-balanced instead (seeded, with replacement, as for
the classifiers): an option for imbalanced tasks such as chestmnist_effusion, where few images
teach the explainer to inpaint (c = 1). Upstream trains
151 epochs of batch 16 on CT slices; the number of epochs here is a choice per task (--epochs).
Upstream's `adv_loss: mse` still selects BCE-with-logits (its code tests the option for being
set, not for its value): we keep BCE.

Validation, each epoch: the loss terms, `val/cf_success` (share of the M0-positive images whose
CF M0 calls negative), `val/cf_l1` (their mean |x - x_cf| in [0, 1] units) and `val/identity_l1`
(mean |x - I_f(x, 0)| on all images, how well the identity condition keeps an image).

Output: outputs/coin/{target}/{variant}/
    model.pt, config.json   the explainer (load with cf_methods.coin.model.load_coin)
    samples/epochNNN.png    validation inputs, CFs, |x - x_cf| (rows)
    lightning/last.ckpt     Lightning checkpoint, discriminator included (continue with --resume)
    logs/metrics.csv        CSVLogger (--resume appends to it, from the checkpoint's epoch on)
    train.log               the stages of every run (appended): settings, per-epoch metrics, timings
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint
except ImportError:  # pragma: no cover
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint

from cf_methods.coin.model import (IDENTITY, INPAINT, MODEL_FILE, build_discriminator, build_explainer, coin_dir,
                                   condition_of, save_coin)
from robust_gcf.core.logs import minutes, setup_logging
from robust_gcf.core.task import load_task
from robust_gcf.training.csv_logger import csv_logger
from robust_gcf.training.lit_datamodule import BinaryTargetDataModule, ImageDataModule
from robust_gcf.training.utils import check_resume_settings, trainer_precision

log = logging.getLogger(__name__)
# settings that may change when resuming: the run's length and where and how it runs
RESUMABLE = ("epochs", "resume", "overwrite", "num_workers", "accelerator", "outputs_root", "data_root", "out_dir",
             "lr", "lr_decay")  # the lr is set per epoch from these, never restored from the checkpoint
EPOCH_METRICS = ("cf_success", "cf_l1", "identity_l1", "g_loss", "d_loss")  # logged after each epoch


def kl_divergence(p_pred: torch.Tensor, p_true: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Upstream's KL(p_true || p_pred) of two Bernoulli distributions, clamped, averaged over the batch."""
    p_pred, p_true = p_pred.clamp(eps, 1 - eps), p_true.clamp(eps, 1 - eps)
    kl = p_true * torch.log(p_true / p_pred) + (1 - p_true) * torch.log((1 - p_true) / (1 - p_pred))
    return kl.mean()


def tv_loss(image: torch.Tensor) -> torch.Tensor:
    """Total variation: mean squared difference of neighbouring pixels, summed over both axes."""
    dw = (image[..., :, :-1] - image[..., :, 1:]).pow(2).mean(dim=(1, 2, 3))
    dh = (image[..., :-1, :] - image[..., 1:, :]).pow(2).mean(dim=(1, 2, 3))
    return (dh + dw).mean()


def real_or_fake(logits: torch.Tensor, real: bool) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, torch.full_like(logits, float(real)))


class LitCOIN(pl.LightningModule):
    def __init__(self, explainer, discriminator, classifier, lr: float = 2e-4, lr_decay: float = 1.0,
                 betas=(0.0, 0.999),
                 lambda_adv: float = 1.0, lambda_kl: float = 5.0, lambda_rec: float = 1.0, lambda_tv: float = 0.05,
                 gen_update_freq: int = 5, sample_dir=None, n_samples: int = 8):
        super().__init__()
        self.save_hyperparameters(ignore=["explainer", "discriminator", "classifier"])
        self.automatic_optimization = False  # two optimizers, the generator updated every gen_update_freq batches
        self.explainer, self.discriminator = explainer, discriminator
        self.classifier = classifier.eval()
        for p in self.classifier.parameters():
            p.requires_grad_(False)
        self._batches_seen = 0
        self._val_samples = None
        self._epoch_started = None

    def train(self, mode: bool = True):
        super().train(mode)
        self.classifier.eval()  # frozen M0, BatchNorm statistics included
        return self

    def epoch_lr(self, epoch: int) -> float:
        """Learning rate of both optimizers in `epoch` (0-based)."""
        return self.hparams.lr * self.hparams.lr_decay ** epoch

    def on_train_epoch_start(self):
        self._epoch_started = time.perf_counter()
        # Overrides the lr a resumed checkpoint restores with its optimizer state.
        lr = self.epoch_lr(self.current_epoch)
        for optimizer in self.optimizers():
            for group in optimizer.param_groups:
                group["lr"] = lr
        self.log("train/lr", lr, on_step=False, on_epoch=True)

    def p_positive(self, x: torch.Tensor) -> torch.Tensor:
        """M0's p(positive) of [-1, 1] images (`ctx.method_classifier("-11")`, threshold at 0.5)."""
        return torch.sigmoid(self.classifier(x).float().view(-1))

    def generator_losses(self, x, x_cf, p, condition):
        h = self.hparams
        target = torch.full_like(condition, IDENTITY)  # every CF should be an image M0 calls negative
        p_desired = torch.where(condition == INPAINT, torch.full_like(p, 1e-6), p)
        losses = {
            "adv": real_or_fake(self.discriminator(x_cf, target), real=True),
            "kl": kl_divergence(self.p_positive(x_cf), p_desired),
            "rec": F.l1_loss(x_cf, x) + F.l1_loss(self.explainer(x_cf, target), x_cf),
            "tv": tv_loss((x - x_cf).abs() / 2 * 255),
        }
        losses["g_loss"] = (h.lambda_adv * losses["adv"] + h.lambda_kl * losses["kl"]
                            + h.lambda_rec * losses["rec"] + h.lambda_tv * losses["tv"])
        return losses

    def discriminator_loss(self, x, x_cf, condition):
        target = torch.full_like(condition, IDENTITY)
        return (real_or_fake(self.discriminator(x, condition), real=True)
                + real_or_fake(self.discriminator(x_cf.detach(), target), real=False)) / 2

    def _inputs(self, batch):
        x = batch["image"] * 2 - 1  # the cache's [0, 1] -> [-1, 1]
        with torch.no_grad():
            p = self.p_positive(x)
        return x, p, condition_of(p)

    def training_step(self, batch, batch_idx):
        opt_g, opt_d = self.optimizers()
        x, p, condition = self._inputs(batch)
        x_cf = self.explainer(x, condition)

        if self._batches_seen % self.hparams.gen_update_freq == 0:
            losses = self.generator_losses(x, x_cf, p, condition)
            opt_g.zero_grad()
            self.manual_backward(losses["g_loss"])
            opt_g.step()
            self.log_dict({f"train/{k}": v.detach() for k, v in losses.items()}, batch_size=len(x))
        self._batches_seen += 1

        d_loss = self.discriminator_loss(x, x_cf, condition)
        opt_d.zero_grad()
        self.manual_backward(d_loss)
        opt_d.step()
        self.log("train/d_loss", d_loss.detach(), prog_bar=True, batch_size=len(x))

    def validation_step(self, batch, batch_idx):
        x, p, condition = self._inputs(batch)
        x_cf = self.explainer(x, condition)
        losses = {**self.generator_losses(x, x_cf, p, condition), "d_loss": self.discriminator_loss(x, x_cf, condition)}
        self.log_dict({f"val/{k}": v for k, v in losses.items()}, batch_size=len(x))

        same = self.explainer(x, torch.full_like(condition, IDENTITY))
        self.log("val/identity_l1", (same - x).abs().mean() / 2, batch_size=len(x))
        positive = condition == INPAINT
        if positive.any():
            flipped = (self.p_positive(x_cf[positive]) < 0.5).float().mean()
            self.log("val/cf_success", flipped, batch_size=int(positive.sum()))
            self.log("val/cf_l1", (x_cf[positive] - x[positive]).abs().mean() / 2, batch_size=int(positive.sum()))
        if batch_idx == 0 and self.hparams.sample_dir:
            n = self.hparams.n_samples
            images, cfs = (x[:n] + 1) / 2, (x_cf[:n] + 1) / 2
            self._val_samples = torch.cat([images, cfs, (images - cfs).abs()]).float().cpu()
            self._sample_columns = len(images)

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return
        if self.trainer.state.fn == "fit" and self._epoch_started is not None:
            metrics = self.trainer.callback_metrics
            values = ", ".join(f"{k} {float(metrics[f'val/{k}']):.4g}" for k in EPOCH_METRICS if f"val/{k}" in metrics)
            log.info(f"epoch {self.current_epoch + 1} of {self.trainer.max_epochs} done in "
                     f"{minutes(self._epoch_started)} at lr {self.epoch_lr(self.current_epoch):.3g}: {values}")
        if self._val_samples is None:
            return
        from torchvision.utils import save_image

        folder = Path(self.hparams.sample_dir)
        folder.mkdir(parents=True, exist_ok=True)
        save_image(self._val_samples, folder / f"epoch{self.current_epoch:03d}.png", nrow=self._sample_columns)
        self._val_samples = None

    def configure_optimizers(self):
        h = self.hparams
        opt_g = torch.optim.Adam(self.explainer.parameters(), lr=h.lr, betas=tuple(h.betas), eps=1e-8)
        opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=h.lr, betas=tuple(h.betas), eps=1e-8)
        return opt_g, opt_d


def parse_setting(text: str):
    """KEY=VALUE, the value read as JSON when it parses (numbers, lists), else as a string."""
    key, sep, value = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--variant", default="m0")
    ap.add_argument("--model", nargs="*", type=parse_setting, default=[],
                    help="network settings as KEY=VALUE (see cf_methods.coin.model.DEFAULT_SETTINGS)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4, help="lr of epoch 1 (may change on resume)")
    ap.add_argument("--lr-decay", type=float, default=1.0,
                    help="factor per epoch: lr * decay^epoch (1.0, upstream: constant; may change on resume)")
    ap.add_argument("--lambda-adv", type=float, default=1.0)
    ap.add_argument("--lambda-kl", type=float, default=5.0)
    ap.add_argument("--lambda-rec", type=float, default=1.0)
    ap.add_argument("--lambda-tv", type=float, default=0.05)
    ap.add_argument("--gen-update-freq", type=int, default=5)
    ap.add_argument("--balanced", action="store_true",
                    help="draw train images class-balanced by the task's label (default: natural distribution)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--precision", default="32-true", help="upstream trains in fp32; auto: bf16/16-mixed on CUDA")
    ap.add_argument("--accelerator", default="auto")
    ap.add_argument("--limit-train-batches", type=float, default=1.0)
    ap.add_argument("--limit-val-batches", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from lightning/last.ckpt")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--out-dir", default=None,
                    help="folder for this run (default outputs/coin/{task}/{variant}); e.g. for sweeps")
    ap.add_argument("--data-root", default=None)
    return ap.parse_args(argv)


def train(args) -> Path:
    ctx = load_task(args.task, args.outputs_root, args.data_root, variant=args.variant)
    out = Path(args.out_dir) if args.out_dir else coin_dir(ctx)
    if (out / MODEL_FILE).exists() and not args.overwrite:
        raise FileExistsError(f"{out / MODEL_FILE} exists; pass --overwrite to replace it")
    last_ckpt = out / "lightning" / "last.ckpt"
    setup_logging(out / "train.log")
    started = time.perf_counter()
    resuming = args.resume and last_ckpt.exists()
    check_resume_settings(out, vars(args), resuming, ignore=RESUMABLE)
    log.info(f"{ctx.name}/{ctx.variant}: COIN training" + (f", resumed from {last_ckpt}" if resuming else ""))
    log.info(f"settings: {vars(args)}")
    pl.seed_everything(args.seed, workers=True)

    cache = ctx.cache()
    loader = dict(batch_size=args.batch_size, num_workers=args.num_workers, augment=False,
                  pin_memory=torch.cuda.is_available())
    if args.balanced:
        dm = BinaryTargetDataModule(cache.path, ctx.target, balance="sampler", sampler_seed=args.seed, **loader)
    else:
        dm = ImageDataModule(cache.path, **loader)
    n_channels, settings = int(cache.manifest.channels), dict(args.model)
    lit = LitCOIN(build_explainer(n_channels, **settings), build_discriminator(n_channels, **settings),
                  ctx.method_classifier("-11"), lr=args.lr, lr_decay=args.lr_decay, lambda_adv=args.lambda_adv, lambda_kl=args.lambda_kl,
                  lambda_rec=args.lambda_rec, lambda_tv=args.lambda_tv, gen_update_freq=args.gen_update_freq,
                  sample_dir=str(out / "samples"))

    precision = trainer_precision(args.precision, args.accelerator, prefer_bf16=True)
    log.info(f"cache {cache.path} ({'class-balanced' if args.balanced else 'natural balance'}), precision {precision}, "
             f"explainer {sum(p.numel() for p in lit.explainer.parameters()) / 1e6:.1f} M and discriminator "
             f"{sum(p.numel() for p in lit.discriminator.parameters()) / 1e6:.1f} M parameters")
    trainer = pl.Trainer(
        max_epochs=args.epochs, accelerator=args.accelerator, precision=precision,
        callbacks=[ModelCheckpoint(dirpath=out / "lightning", filename="epoch{epoch:03d}", 
                                   auto_insert_metric_name=False,
                                   save_last=True, save_top_k=-1,
                                   every_n_epochs=1, 
                                   enable_version_counter=False)],
        logger=csv_logger(out, resume_from=last_ckpt if resuming else None),
        limit_train_batches=args.limit_train_batches, limit_val_batches=args.limit_val_batches)
    trainer.fit(lit, datamodule=dm, ckpt_path=str(last_ckpt) if resuming else None)
    log.info(f"trained {trainer.current_epoch} epochs ({trainer.num_training_batches} batches each) "
             f"in {minutes(started)}")

    val = {k: float(v) for k, v in trainer.validate(lit, datamodule=dm, verbose=False)[0].items()}
    lit.explainer.cpu().eval()
    training = {k: v for k, v in vars(args).items() if k not in ("model", "outputs_root", "data_root")}
    save_coin(lit.explainer, out, extra={
        "task": ctx.name, "variant": ctx.variant, "cache_resolution": int(cache.manifest.resolution),
        "crop": cache.manifest.crop, "training": training, "precision": precision,
        "epochs_run": int(trainer.current_epoch), "val": {k: v for k, v in val.items() if not math.isnan(v)},
        "n_params": sum(p.numel() for p in lit.explainer.parameters())})
    log.info("final validation: " + ", ".join(f"{k} {v:.4g}" for k, v in sorted(val.items())))
    log.info(f"done in {minutes(started)}, saved to {out}")
    return out


def main(argv=None) -> Path:
    return train(parse_args(argv))


if __name__ == "__main__":
    main()
