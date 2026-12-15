"""Train VAEX, the classifier-conditioned hierarchical VAE, for one task. Run from the repository root:

    python -m cf_methods.hvae.train --task celeba_smiling
    python -m cf_methods.hvae.train --task celeba_young --balanced
    python -m cf_methods.hvae.train --task chestmnist_effusion --model h_dims=[16,32,64,128,256,512]

The recipe is upstream's (VAEX commit 6ca37c4): Adam (lr 1e-3), 50 epochs of batch 32, the
learning rate times 0.5987 after epochs 10, 20, 30 and 40, no augmentation, loss
NLL + 100 * KLD_FB (cf_methods/hvae/losses.py), every train image of the task's cache in its
natural class balance (labels are not used). With --balanced, the task's labelled train images
are drawn class-balanced instead (seeded, with replacement, as for the classifiers): an option
for imbalanced tasks such as celeba_young, where strong negative conditions are rare. The
condition of each image is M0's probability, computed on the fly by the frozen classifier, at
the cache's 128 px; VAEX itself sees the images upsampled to 129 px.

Validation, each epoch: loss terms, PSNR of the reconstructions, and `val/cf_success_r{r}` for each
relaxation r in --val-relaxations: on the images M0 calls positive, the fraction whose
counterfactual at relaxation r M0 calls negative. Relaxation is a generation setting
(`--method-config relaxation=...`), so these curves show which r to generate with.

Output: outputs/hvae/{target}/{variant}/
    model.pt, config.json   the VAEX (load with cf_methods.hvae.model.load_hvae)
    samples/epochNNN.png    validation inputs, reconstructions, then CFs per relaxation (rows)
    lightning/last.ckpt     Lightning checkpoint (continue with --resume)
    logs/metrics.csv        CSVLogger (--resume appends to it, from the checkpoint's epoch on)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

try:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint
except ImportError:  # pragma: no cover
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint

from cf_methods.hvae.losses import GaussianNLL, free_bits_kld
from cf_methods.hvae.model import (MODEL_FILE, TARGET_CLASS, build_vaex, classifier_log_probs, from_vaex, hvae_dir,
                                   save_hvae, to_vaex)
from cf_methods.hvae.vaex.data.structures import Inputs
from robust_gcf.core.task import load_task
from robust_gcf.training.csv_logger import csv_logger
from robust_gcf.training.lit_datamodule import BinaryTargetDataModule, ImageDataModule
from robust_gcf.training.utils import check_resume_settings, trainer_precision

# upstream: gamma ** 4 = 0.1285, the learning rate after the last milestone
LR_GAMMA, LR_MILESTONES = 0.5987369392383789, (10, 20, 30, 40)
VAL_RELAXATIONS = (1.0, 0.8, 0.6, 0.4)  # upstream reports 1.0 down to 0.2
# settings that may change when resuming: the run's length and where and how it runs
RESUMABLE = ("epochs", "resume", "overwrite", "num_workers", "accelerator", "outputs_root", "data_root")


class LitHVAE(pl.LightningModule):
    def __init__(self, vaex, classifier, lr: float = 1e-3, c_kld: float = 100.0, freebits: float = 1.0,
                 nll_momentum: float = 0.9, val_relaxations=VAL_RELAXATIONS, sample_dir=None,
                 n_samples: int = 8):
        super().__init__()
        self.save_hyperparameters(ignore=["vaex", "classifier"])
        self.vaex = vaex
        self.classifier = classifier.eval()
        for p in self.classifier.parameters():
            p.requires_grad_(False)
        x_dim = vaex.settings["x_dim"]
        self.nll = GaussianNLL((vaex.settings["n_channels"], x_dim, x_dim), momentum=nll_momentum)
        self._val_samples = None

    def train(self, mode: bool = True):
        super().train(mode)
        self.classifier.eval()  # frozen M0, BatchNorm statistics included
        return self

    def _step(self, x: torch.Tensor):
        """(losses, inputs at VAEX's resolution, reconstructions, M0's log-probabilities)."""
        log_probs = classifier_log_probs(self.classifier, x)
        image = to_vaex(x, self.vaex.settings["x_dim"])
        outputs = self.vaex(Inputs(image, log_probs=log_probs))
        losses = {**self.nll(outputs.recon, image), **free_bits_kld(outputs, self.hparams.freebits)}
        losses["loss"] = losses["nll"] + self.hparams.c_kld * losses["kld_fb"]
        return losses, image, outputs.recon, log_probs

    def training_step(self, batch, batch_idx):
        x = batch["image"]
        losses, *_ = self._step(x)
        self.log("train/loss", losses["loss"], prog_bar=True, batch_size=len(x))
        self.log_dict({f"train/{k}": v.detach() for k, v in losses.items() if k != "loss"}, batch_size=len(x))
        return losses["loss"]

    def validation_step(self, batch, batch_idx):
        x = batch["image"]
        losses, image, recon, log_probs = self._step(x)
        mse = (recon.float() - image).pow(2).flatten(1).mean(1)
        psnr = (10 * torch.log10(1 / mse.clamp_min(1e-10))).mean()
        self.log_dict({f"val/{k}": v for k, v in losses.items()}, batch_size=len(x))
        self.log("val/psnr", psnr, batch_size=len(x))

        positive = log_probs[:, 1] > log_probs[:, 0]
        all_cfs = []
        for relaxation in self.hparams.val_relaxations:
            cfs = self.vaex.generate_counterfactual(image, TARGET_CLASS, relaxation=float(relaxation)).recon
            all_cfs.append(cfs)
            if positive.any():
                cf_log_probs = classifier_log_probs(self.classifier, from_vaex(cfs, x.shape[-1]))
                success = (cf_log_probs[positive, 0] > cf_log_probs[positive, 1]).float().mean()
                self.log(f"val/cf_success_r{float(relaxation):.1f}", success, batch_size=int(positive.sum()))
        if batch_idx == 0 and self.hparams.sample_dir:
            n = self.hparams.n_samples
            self._val_samples = torch.cat([image[:n], recon[:n], *(c[:n] for c in all_cfs)]).float().cpu()
            self._sample_columns = len(image[:n])

    def on_validation_epoch_end(self):
        if self._val_samples is None or self.trainer.sanity_checking:
            return
        from torchvision.utils import save_image

        folder = Path(self.hparams.sample_dir)
        folder.mkdir(parents=True, exist_ok=True)
        save_image(self._val_samples, folder / f"epoch{self.current_epoch:03d}.png",
                   nrow=self._sample_columns)
        self._val_samples = None

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.vaex.parameters(), lr=self.hparams.lr)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=list(LR_MILESTONES), gamma=LR_GAMMA)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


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
                    help="VAEX settings as KEY=VALUE (see cf_methods.hvae.model.DEFAULT_SETTINGS)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--c-kld", type=float, default=100.0)
    ap.add_argument("--freebits", type=float, default=1.0)
    ap.add_argument("--nll-momentum", type=float, default=0.9)
    ap.add_argument("--val-relaxations", type=float, nargs="+", default=list(VAL_RELAXATIONS),
                    help="relaxations whose CF success is logged each validation epoch")
    ap.add_argument("--balanced", action="store_true",
                    help="draw train images class-balanced by the task's label (default: natural distribution)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--precision", default="auto", help="auto: bf16/16-mixed on CUDA, 32-true otherwise")
    ap.add_argument("--accelerator", default="auto")
    ap.add_argument("--limit-train-batches", type=float, default=1.0)
    ap.add_argument("--limit-val-batches", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from lightning/last.ckpt")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None)
    return ap.parse_args(argv)


def train(args) -> Path:
    ctx = load_task(args.task, args.outputs_root, args.data_root, variant=args.variant)
    out = hvae_dir(ctx)
    if (out / MODEL_FILE).exists() and not args.overwrite:
        raise FileExistsError(f"{out / MODEL_FILE} exists; pass --overwrite to replace it")
    last_ckpt = out / "lightning" / "last.ckpt"
    resuming = args.resume and last_ckpt.exists()
    check_resume_settings(out, vars(args), resuming, ignore=RESUMABLE)
    pl.seed_everything(args.seed, workers=True)

    cache = ctx.cache()
    loader = dict(batch_size=args.batch_size, num_workers=args.num_workers, augment=False,
                  pin_memory=torch.cuda.is_available())
    if args.balanced:
        dm = BinaryTargetDataModule(cache.path, ctx.target, balance="sampler", sampler_seed=args.seed, **loader)
    else:
        dm = ImageDataModule(cache.path, **loader)
    vaex = build_vaex(int(cache.manifest.channels), **dict(args.model))
    lit = LitHVAE(vaex, ctx.method_classifier("01", two_class=True), 
                  lr=args.lr, c_kld=args.c_kld,
                  freebits=args.freebits, nll_momentum=args.nll_momentum,
                  val_relaxations=tuple(args.val_relaxations), 
                  sample_dir=str(out / "samples"))

    precision = trainer_precision(args.precision, args.accelerator, prefer_bf16=True)
    trainer = pl.Trainer(
        max_epochs=args.epochs, accelerator=args.accelerator, precision=precision,
        callbacks=[ModelCheckpoint(dirpath=out / "lightning", save_last=True, 
                                   save_top_k=2, monitor='val/loss', 
                                   every_n_epochs=5, enable_version_counter=False)],
        logger=csv_logger(out, resume_from=last_ckpt if resuming else None),
        limit_train_batches=args.limit_train_batches, limit_val_batches=args.limit_val_batches)
    trainer.fit(lit, datamodule=dm, ckpt_path=str(last_ckpt) if resuming else None)

    val = {k: float(v) for k, v in trainer.validate(lit, datamodule=dm, verbose=False)[0].items()}
    lit.vaex.cpu().eval()
    training = {k: v for k, v in vars(args).items() if k not in ("model", "outputs_root", "data_root")}
    save_hvae(lit.vaex, out, extra={
        "task": ctx.name, "variant": ctx.variant, "cache_resolution": int(cache.manifest.resolution),
        "crop": cache.manifest.crop, "training": training, "precision": precision,
        "epochs_run": int(trainer.current_epoch), "steps": int(trainer.global_step),
        "val": {k: v for k, v in val.items() if not math.isnan(v)},
        "n_params": sum(p.numel() for p in lit.vaex.parameters())})
    print(f"[hvae] {ctx.name}/{ctx.variant}: " + ", ".join(f"{k} {v:.4g}" for k, v in sorted(val.items())))
    print(f"[hvae] saved to {out}")
    return out


def main(argv=None) -> Path:
    return train(parse_args(argv))


if __name__ == "__main__":
    main()
