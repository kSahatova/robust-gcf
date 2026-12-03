"""Train one image VAE (dataset x autoencoder config) from a composed Hydra config.

Steps:
  1. open the image cache (built from the raw files on first use)
  2. fit `LitAutoencoder` on every train image of the dataset (no labels, natural distribution);
     validation reconstructions are logged and saved each epoch; the test split is never used
  3. keep the LAST model (with a GAN, validation L1/LPIPS can rise while images get sharper,
     so "best by val loss" would pick a pre-GAN model)
  4. write outputs/autoencoders/{dataset}/{name}/:
       hf/                   diffusers model (load with robust_gcf.models.autoencoder.load_autoencoder)
       meta.json             AutoencoderMeta
       metrics.json          final validation metrics, training summary
       config.yaml           fully resolved config of this run
       samples/epochNNN.png  validation inputs (top) and reconstructions (bottom)
       lightning/last.ckpt   Lightning checkpoint (resume with train.resume=true)
       logs/metrics.csv      per-step / per-epoch logs (CSVLogger)

Entry point: scripts/train_autoencoder.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

try:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
except ImportError:  # pragma: no cover
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger

from robust_gcf.core.paths import autoencoder_dir
from robust_gcf.core.schemas import AutoencoderMeta
from robust_gcf.data.datasets import load_dataset
from robust_gcf.training.lit_datamodule import ImageDataModule
from robust_gcf.models.autoencoder import HF_DIR, build_autoencoder, save_autoencoder
from robust_gcf.training.lit_autoencoder import LitAutoencoder
from robust_gcf.training.utils import trainer_precision

LOSS_KEYS = ("perceptual_weight", "lpips_net", "lpips_pretrained", "kl_weight", "sample_posterior",
             "disc_weight", "disc_start", "disc_layers")


def build_perceptual(cfg: DictConfig):
    if float(cfg.train.perceptual_weight) <= 0:
        return None
    import lpips

    return lpips.LPIPS(net=cfg.train.lpips_net, verbose=False,
                       pnet_rand=not bool(cfg.train.get("lpips_pretrained", True)))


def train(cfg: DictConfig) -> Path:
    if cfg.get("epochs") is not None:  # `epochs=N` on the command line overrides train.max_epochs
        cfg.train.max_epochs = int(cfg.epochs)
    a = cfg.autoencoder
    out = autoencoder_dir(cfg.paths.outputs_root, cfg.dataset.name, a.name)
    last_ckpt = out / "lightning" / "last.ckpt"
    resume = bool(cfg.train.resume) and last_ckpt.exists()
    if (out / HF_DIR).exists() and not cfg.train.overwrite:
        raise FileExistsError(f"{out / HF_DIR} exists; pass train.overwrite=true to replace it")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")

    pl.seed_everything(int(cfg.seed), workers=True)

    # ---- data (one autoencoder per dataset; labels are not used)
    cache = load_dataset(cfg.dataset.name, cfg.dataset.raw_root, cfg.paths.data_root,
                         int(cfg.dataset.cache_resolution), cfg.dataset.crop,
                         download=bool(cfg.dataset.get("download", False)),
                         num_workers=max(int(cfg.train.num_workers), 1))
    dm = ImageDataModule(cache.path, batch_size=int(cfg.train.batch_size),
                         eval_batch_size=int(cfg.train.eval_batch_size),
                         num_workers=int(cfg.train.num_workers), augment=cfg.dataset.augment,
                         pin_memory=torch.cuda.is_available())

    # ---- model
    ae = build_autoencoder(
        int(cache.manifest.channels), block_out_channels=list(a.block_out_channels),
        layers_per_block=a.layers_per_block, latent_channels=a.latent_channels,
        norm_num_groups=a.norm_num_groups, pretrained=a.get("pretrained"),
        pretrained_subfolder=a.get("pretrained_subfolder"))
    t = cfg.train
    lit = LitAutoencoder(
        ae, perceptual=build_perceptual(cfg), lr=float(t.lr), betas=list(t.betas),
        perceptual_weight=float(t.perceptual_weight), kl_weight=float(t.kl_weight),
        sample_posterior=bool(t.sample_posterior),
        disc_weight=float(t.disc_weight), disc_start=int(t.disc_start), disc_layers=int(t.disc_layers),
        sample_dir=str(out / "samples"), n_samples=int(t.n_samples))

    # ---- fit
    ckpt = ModelCheckpoint(dirpath=out / "lightning", save_last=True, save_top_k=0,
                           enable_version_counter=False)
    precision = trainer_precision(cfg.train.precision, cfg.train.accelerator, prefer_bf16=True)
    trainer = pl.Trainer(
        max_epochs=int(t.max_epochs), max_steps=-1 if t.get("max_steps") is None else int(t.max_steps),
        accelerator=t.accelerator,
        devices=t.devices, 
        precision=precision,
        deterministic=t.deterministic, 
        callbacks=[ckpt],
        logger=CSVLogger(save_dir=str(out), name="logs", version=""),
        limit_train_batches=t.limit_train_batches, 
        limit_val_batches=t.limit_val_batches,
        log_every_n_steps=int(t.log_every_n_steps))
    trainer.fit(lit, datamodule=dm, ckpt_path=str(last_ckpt) if resume else None)

    # ---- final validation of the last model
    val = {k: float(v) for k, v in trainer.validate(lit, datamodule=dm, verbose=False)[0].items()}
    lit.ae.cpu().eval()
    summary = {"epochs_run": int(trainer.current_epoch), "ae_steps": int(lit.ae_steps),
               "gan_active_at_end": lit.gan_active, "resumed": resume, "precision": precision,
               "n_params": sum(p.numel() for p in lit.ae.parameters())}
    clean = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in val.items()}
    (out / "metrics.json").write_text(json.dumps({"val": clean, "training": summary}, indent=2),
                                      encoding="utf-8")

    meta = AutoencoderMeta(
        name=a.name, dataset=cfg.dataset.name, channels=int(cache.manifest.channels),
        cache_resolution=int(cache.manifest.resolution), crop=cache.manifest.crop,
        latent_shape=list(lit.ae.latent_shape(int(cache.manifest.resolution))),
        pretrained=a.get("pretrained"), seed=int(cfg.seed),
        loss={k: OmegaConf.to_container(t, resolve=True)[k] for k in LOSS_KEYS},
        metrics={k: v for k, v in val.items() if not math.isnan(v)})
    save_autoencoder(lit.ae, meta, out)
    print(f"[train_ae] {cfg.dataset.name}/{a.name}: val L1={val.get('val/l1', math.nan):.4f}  "
          f"LPIPS={val.get('val/lpips', math.nan):.4f}  PSNR={val.get('val/psnr', math.nan):.2f} dB  "
          f"latent={tuple(meta.latent_shape)}")
    print(f"[train_ae] saved to {out}")
    return out
