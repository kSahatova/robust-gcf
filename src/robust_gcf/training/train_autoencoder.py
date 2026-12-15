"""Train one image VAE (dataset x autoencoder config) from a composed Hydra config.

Steps:
  1. open the image cache at the autoencoder's resolution (`autoencoder.resolution`, default the
     dataset's cache resolution; built from the raw files on first use)
  2. build the VAE; with `autoencoder.pretrained` start from torch-vae weights (64 px)
  3. fit `LitAutoencoder` on every train image of the dataset (no labels, natural distribution);
     validation reconstructions are logged and saved each epoch; the test split is never used.
     `epochs=0` skips this: the pretrained weights are only validated and stored
  4. keep the last model and write outputs/autoencoders/{dataset}/{name}/:
       model.pt              state_dict (load with robust_gcf.models.autoencoder.load_autoencoder)
       meta.json             AutoencoderMeta
       metrics.json          final validation metrics, training summary
       config.yaml           fully resolved config of this run
       samples/epochNNN.png  validation inputs (top) and reconstructions (bottom)
       lightning/last.ckpt   Lightning checkpoint (resume with train.resume=true)
       logs/metrics.csv      per-step / per-epoch logs (CSVLogger, continued on resume)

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
except ImportError:  # pragma: no cover
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint

from robust_gcf.core.paths import autoencoder_dir
from robust_gcf.core.schemas import AutoencoderMeta
from robust_gcf.training.csv_logger import csv_logger
from robust_gcf.data.datasets import load_dataset
from robust_gcf.training.lit_datamodule import ImageDataModule
from robust_gcf.models.autoencoder import MODEL_FILE, Autoencoder, load_torch_vae_weights, save_autoencoder
from robust_gcf.training.lit_autoencoder import LitAutoencoder
from robust_gcf.training.utils import check_resume_settings, trainer_precision

LOSS_KEYS = ("kl_weight", "lr", "weight_decay")

# settings that may change when resuming: the run's length and where and how it runs
RESUMABLE = ("epochs", "train.max_epochs", "train.max_steps", "train.resume", "train.overwrite", "train.num_workers",
             "train.accelerator", "train.devices", "paths", "dataset.raw_root", "dataset.download")


def train(cfg: DictConfig) -> Path:
    if cfg.get("epochs") is not None:  # `epochs=N` on the command line overrides train.max_epochs
        cfg.train.max_epochs = int(cfg.epochs)
    a = cfg.autoencoder
    out = autoencoder_dir(cfg.paths.outputs_root, cfg.dataset.name, a.name)
    last_ckpt = out / "lightning" / "last.ckpt"
    resume = bool(cfg.train.resume) and last_ckpt.exists()
    if (out / MODEL_FILE).exists() and not cfg.train.overwrite:
        raise FileExistsError(f"{out / MODEL_FILE} exists; pass train.overwrite=true to replace it")
    out.mkdir(parents=True, exist_ok=True)
    check_resume_settings(out, OmegaConf.to_container(cfg, resolve=True), resume, ignore=RESUMABLE)
    (out / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")

    pl.seed_everything(int(cfg.seed), workers=True)

    # ---- data (one autoencoder per dataset; labels are not used)
    resolution = int(a.resolution or cfg.dataset.cache_resolution)
    cache = load_dataset(cfg.dataset.name, cfg.dataset.raw_root, cfg.paths.data_root, resolution, cfg.dataset.crop,
                         download=bool(cfg.dataset.get("download", False)),
                         num_workers=max(int(cfg.train.num_workers), 1))
    dm = ImageDataModule(cache.path, batch_size=int(cfg.train.batch_size),
                         eval_batch_size=int(cfg.train.eval_batch_size),
                         num_workers=int(cfg.train.num_workers), augment=cfg.dataset.augment,
                         pin_memory=torch.cuda.is_available())

    # ---- model
    ae = Autoencoder(int(cache.manifest.channels), latent_dims=int(a.latent_dims),
                     max_filters=int(a.max_filters), resolution=resolution)
    if a.get("pretrained"):
        load_torch_vae_weights(ae, a.pretrained)
    t = cfg.train
    lit = LitAutoencoder(ae, lr=float(t.lr), weight_decay=float(t.weight_decay), kl_weight=float(t.kl_weight),
                         sample_dir=str(out / "samples"), n_samples=int(t.n_samples))

    # ---- fit
    ckpt = ModelCheckpoint(dirpath=out / "lightning", 
                           save_last=True, save_top_k=2, 
                           every_n_epochs=5,  monitor='val/loss',
                           enable_version_counter=False)
    precision = trainer_precision(cfg.train.precision, cfg.train.accelerator, prefer_bf16=True)
    trainer = pl.Trainer(
        max_epochs=int(t.max_epochs), max_steps=-1 if t.get("max_steps") is None else int(t.max_steps),
        accelerator=t.accelerator,
        devices=t.devices, 
        precision=precision,
        deterministic=t.deterministic, 
        callbacks=[ckpt],
        logger=csv_logger(out, resume_from=last_ckpt if resume else None),
        limit_train_batches=t.limit_train_batches, 
        limit_val_batches=t.limit_val_batches,
        log_every_n_steps=int(t.log_every_n_steps))
    if int(t.max_epochs) > 0:
        trainer.fit(lit, datamodule=dm, ckpt_path=str(last_ckpt) if resume else None)

    # ---- final validation of the last model
    val = {k: float(v) for k, v in trainer.validate(lit, datamodule=dm, verbose=False)[0].items()}
    lit.ae.cpu().eval()
    summary = {"epochs_run": int(trainer.current_epoch), "steps": int(trainer.global_step),
               "resumed": resume, "precision": precision,
               "n_params": sum(p.numel() for p in lit.ae.parameters())}
    clean = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in val.items()}
    (out / "metrics.json").write_text(json.dumps({"val": clean, "training": summary}, indent=2),
                                      encoding="utf-8")

    meta = AutoencoderMeta(
        name=a.name, dataset=cfg.dataset.name, channels=int(cache.manifest.channels),
        cache_resolution=int(cache.manifest.resolution), crop=cache.manifest.crop,
        latent_shape=[lit.ae.latent_dims],
        pretrained=a.get("pretrained"), seed=int(cfg.seed),
        loss={k: OmegaConf.to_container(t, resolve=True)[k] for k in LOSS_KEYS},
        metrics={k: v for k, v in val.items() if not math.isnan(v)})
    save_autoencoder(lit.ae, meta, out)
    print(f"[train_ae] {cfg.dataset.name}/{a.name}: val MSE={val.get('val/mse', math.nan):.5f}  "
          f"PSNR={val.get('val/psnr', math.nan):.2f} dB  latent={tuple(meta.latent_shape)}")
    print(f"[train_ae] saved to {out}")
    return out
