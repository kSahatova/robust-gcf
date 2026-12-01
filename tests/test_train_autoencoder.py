"""End-to-end autoencoder training on the tiny synthetic datasets (CPU, a few steps)."""
import json
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

from robust_gcf.core.schemas import AutoencoderMeta
from robust_gcf.data.datasets import ImageCache
from robust_gcf.models.autoencoder import load_autoencoder
from robust_gcf.training.train_autoencoder import train

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _cfg(dataset, autoencoder, raw_root, tmp_path, extra=()):
    overrides = [
        f"dataset={dataset}",
        f"autoencoder={autoencoder}",
        f"paths.data_root={tmp_path / 'data'}",
        f"paths.outputs_root={tmp_path / 'outputs'}",
        f"dataset.raw_root={raw_root}",
        "dataset.cache_resolution=64",
        "autoencoder.block_out_channels=[32,64]",   # tiny: 64 px -> 32 x 32 latent
        "autoencoder.layers_per_block=1",
        "train.max_epochs=2",
        "train.batch_size=4",
        "train.eval_batch_size=4",
        "train.num_workers=0",
        "train.accelerator=cpu",
        "train.lpips_pretrained=false",              # no VGG download in tests
        "train.disc_start=1",                        # GAN joins at the second step
        "train.log_every_n_steps=1",
        *extra,
    ]
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        return compose("autoencoder", overrides=overrides)


@pytest.mark.parametrize("dataset,raw,ae_cfg", [("celeba", "celeba_root", "kl_f8"),
                                                ("chestmnist", "chest_root", "kl_f8")])
def test_train_autoencoder_end_to_end(dataset, raw, ae_cfg, request, tmp_path):
    cfg = _cfg(dataset, ae_cfg, request.getfixturevalue(raw), tmp_path)
    out = train(cfg)

    assert out == tmp_path / "outputs" / "autoencoders" / dataset / ae_cfg
    for f in ("hf/config.json", "meta.json", "metrics.json", "config.yaml",
              "lightning/last.ckpt", "logs/metrics.csv", "samples/epoch001.png"):
        assert (out / f).exists(), f
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["training"]["gan_active_at_end"] is True
    assert metrics["training"]["ae_steps"] > 1

    meta = AutoencoderMeta.load(out / "meta.json")
    assert meta.name == ae_cfg and meta.dataset == dataset
    assert meta.channels == cfg.dataset.channels and meta.latent_shape == [4, 32, 32]

    ae = load_autoencoder(out)
    assert not any(p.requires_grad for p in ae.parameters())
    cache = ImageCache(next((tmp_path / "data" / "cache" / dataset).iterdir()))
    x = torch.stack([torch.from_numpy(cache[i].transpose(2, 0, 1).copy()).float() / 255 for i in range(3)])
    with torch.no_grad():
        z = ae.encode(x)
        x_rec = ae.decode(z)
    assert tuple(z.shape) == (3, 4, 32, 32) and x_rec.shape == x.shape

    # latents are optimisable through the frozen decoder (what REVISE needs)
    z = z.clone().requires_grad_(True)
    ae.decode(z).sum().backward()
    assert z.grad is not None and z.grad.abs().sum() > 0

    with pytest.raises(FileExistsError):  # no silent overwrite
        train(cfg)


def test_resume_continues_from_last_checkpoint(chest_root, tmp_path):
    cfg = _cfg("chestmnist", "kl_f8", chest_root, tmp_path, ["train.max_epochs=1", "train.disc_weight=0"])
    out = train(cfg)
    steps_1 = json.loads((out / "metrics.json").read_text())["training"]["ae_steps"]
    cfg = _cfg("chestmnist", "kl_f8", chest_root, tmp_path,
               ["train.max_epochs=2", "train.disc_weight=0", "train.overwrite=true"])
    train(cfg)
    training = json.loads((out / "metrics.json").read_text())["training"]
    assert training["resumed"] is True and training["ae_steps"] == 2 * steps_1


def test_configs_compose():
    for name in ("kl_f8", "kl_f16"):
        with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
            cfg = compose("autoencoder", overrides=[f"autoencoder={name}"])
        assert cfg.autoencoder.name == name and cfg.dataset.name == "celeba"
        assert cfg.train.max_epochs == 20 and "early_stopping_patience" not in cfg.train
