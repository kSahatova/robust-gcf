"""Image VAE: training on the tiny synthetic datasets, importing torch-vae weights, and
reconstruction metrics (CPU, a few steps)."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir

from robust_gcf.core.schemas import AutoencoderMeta
from robust_gcf.evaluation.evaluate_autoencoder import evaluate_reconstructions, load_images, summarize
from robust_gcf.models.autoencoder import Autoencoder, load_autoencoder, load_torch_vae_weights
from robust_gcf.training.train_autoencoder import train

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TINY = ["autoencoder.latent_dims=8", "autoencoder.max_filters=16"]


def _cfg(dataset, autoencoder, raw_root, tmp_path, extra=()):
    overrides = [
        f"dataset={dataset}",
        f"autoencoder={autoencoder}",
        f"paths.data_root={tmp_path / 'data'}",
        f"paths.outputs_root={tmp_path / 'outputs'}",
        f"dataset.raw_root={raw_root}",
        "dataset.cache_resolution=64",
        *TINY,
        "train.max_epochs=2",
        "train.batch_size=4",
        "train.eval_batch_size=4",
        "train.num_workers=0",
        "train.accelerator=cpu",
        "train.log_every_n_steps=1",
        *extra,
    ]
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        return compose("autoencoder", overrides=overrides)


@pytest.mark.parametrize("dataset,raw", [("celeba", "celeba_root"), ("chestmnist", "chest_root")])
def test_train_autoencoder_end_to_end(dataset, raw, request, tmp_path):
    cfg = _cfg(dataset, "torch_vae", request.getfixturevalue(raw), tmp_path)
    out = train(cfg)

    assert out == tmp_path / "outputs" / "autoencoders" / dataset / "torch_vae"
    for f in ("model.pt", "meta.json", "metrics.json", "config.yaml",
              "lightning/last.ckpt", "logs/metrics.csv", "samples/epoch001.png"):
        assert (out / f).exists(), f
    assert json.loads((out / "metrics.json").read_text())["training"]["steps"] > 1

    meta = AutoencoderMeta.load(out / "meta.json")
    assert meta.name == "torch_vae" and meta.dataset == dataset and meta.latent_shape == [8]
    assert meta.architecture == {"channels": cfg.dataset.channels, "latent_dims": 8, "max_filters": 16,
                                 "resolution": 64}

    ae = load_autoencoder(out)
    assert not any(p.requires_grad for p in ae.parameters())
    x, ids = load_images(ae, "val", 2, tmp_path / "data")  # the tiny datasets have 2 val images
    with torch.no_grad():
        z = ae.encode(x)
        x_rec = ae.decode(z)
    assert tuple(z.shape) == (2, 8) and x_rec.shape == x.shape == (2, cfg.dataset.channels, 64, 64)
    assert len(ids) == 2 and 0 <= x_rec.min() and x_rec.max() <= 1

    # latents are optimisable through the frozen decoder (what REVISE needs)
    z = z.clone().requires_grad_(True)
    ae.decode(z).sum().backward()
    assert z.grad is not None and z.grad.abs().sum() > 0

    with pytest.raises(FileExistsError):  # no silent overwrite
        train(cfg)


def test_resume_continues_from_last_checkpoint(chest_root, tmp_path):
    out = train(_cfg("chestmnist", "torch_vae", chest_root, tmp_path, ["train.max_epochs=1"]))
    steps_1 = json.loads((out / "metrics.json").read_text())["training"]["steps"]
    train(_cfg("chestmnist", "torch_vae", chest_root, tmp_path, ["train.max_epochs=2", "train.overwrite=true"]))
    training = json.loads((out / "metrics.json").read_text())["training"]
    assert training["resumed"] is True and training["steps"] == 2 * steps_1


def torch_vae_checkpoint(path, **architecture):
    """A checkpoint in torch-vae's format: our layer names plus its unused shortcut layers."""
    torch.manual_seed(1)
    ae = Autoencoder(**architecture)
    state = {**ae.state_dict(), "encoder.shortcut2.weight": torch.zeros(1), "decoder.shortcut1.bias": torch.zeros(1)}
    torch.save(state, path)
    return ae


def test_pretrained_weights_are_imported_without_training(celeba_root, tmp_path):
    weights = tmp_path / "vae.pth"
    original = torch_vae_checkpoint(weights, channels=3, latent_dims=8, max_filters=16, resolution=64)
    out = train(_cfg("celeba", "torch_vae_pretrained", celeba_root, tmp_path,
                     [f"autoencoder.pretrained={weights}", "epochs=0"]))
    imported = load_autoencoder(out)
    assert all(torch.equal(v, imported.state_dict()[k]) for k, v in original.state_dict().items())
    assert imported.meta.pretrained == str(weights) and imported.meta.cache_resolution == 64
    assert json.loads((out / "metrics.json").read_text())["training"]["steps"] == 0


def test_weights_that_do_not_fit_are_rejected(tmp_path):
    torch_vae_checkpoint(tmp_path / "vae.pth", channels=3, latent_dims=8, max_filters=16, resolution=64)
    with pytest.raises(ValueError, match="does not fit"):
        load_torch_vae_weights(Autoencoder(3, latent_dims=8, max_filters=16, resolution=128), tmp_path / "vae.pth")


def test_reconstruction_metrics_and_m0_agreement():
    ae = Autoencoder(1, latent_dims=8, max_filters=16, resolution=16).freeze()
    x = torch.rand(5, 1, 16, 16)
    always_positive = SimpleNamespace(predict_proba=lambda images: torch.full((len(images),), 0.9))
    ctx = SimpleNamespace(classifier=lambda device: always_positive, threshold=0.5)
    per_image, reconstructions = evaluate_reconstructions(ae, x, ctx, batch_size=2)
    assert len(per_image) == 5 and reconstructions.shape == x.shape
    assert torch.allclose(torch.tensor(per_image["mse"].values), (reconstructions - x).pow(2).flatten(1).mean(1))
    summary = summarize(per_image)
    assert summary["same_prediction_rate"] == 1.0 and summary["mean_abs_p_change"] == 0.0
    assert "same_prediction_rate" not in summarize(evaluate_reconstructions(ae, x)[0])


def test_configs_compose():
    for name in ("torch_vae", "torch_vae_pretrained"):
        with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
            # the roots default to Hydra's run folder, which a plain compose does not set
            cfg = compose("autoencoder", overrides=[f"autoencoder={name}", "paths.data_root=data",
                                                    "paths.outputs_root=outputs"])
        assert cfg.autoencoder.name == name and cfg.dataset.name == "celeba"
    assert cfg.autoencoder.resolution == 64 and cfg.autoencoder.pretrained.endswith(
        "outputs/autoencoders/celeba/vae_filters_0128_dims_0064.pth")
