"""REVISE on a tiny untrained VAE with a brightness classifier (CPU, no checkpoint needed)."""
from types import SimpleNamespace

import pytest
import torch

from cf_methods.revise.wrapper import REVISE, find_autoencoder
from robust_gcf.core.schemas import AutoencoderMeta
from robust_gcf.cf import load_method
from robust_gcf.models.autoencoder import Autoencoder, save_autoencoder


def tiny_revise(**settings):
    """REVISE with a random tiny VAE; the classifier's logit falls with the image's brightness."""
    torch.manual_seed(0)
    method = REVISE(**{"max_iter": 100, "lr": 0.05, **settings})
    method._autoencoder = Autoencoder(3, latent_dims=8, max_filters=16, resolution=16).freeze()
    method.classifier = lambda x: 40 * (x.mean((1, 2, 3)) - 0.5)  # positive when bright
    return method


def bright_images(n=2):
    return torch.full((n, 3, 16, 16), 0.6) + 0.05 * torch.rand(n, 3, 16, 16)


def test_revise_finds_valid_counterfactuals():
    x = bright_images()
    cfs, extras = tiny_revise(distance_weight=0.1).generate_batch(x)
    assert cfs.shape == x.shape and 0 <= cfs.min() and cfs.max() <= 1
    assert all(e["found"] and e["logit"] <= 0 for e in extras)
    logits = 40 * (cfs.mean((1, 2, 3)) - 0.5)
    assert torch.allclose(logits, torch.tensor([e["logit"] for e in extras]), atol=1e-4)


def test_higher_confidence_needs_a_lower_logit():
    method = tiny_revise(distance_weight=0.01, target_confidence=0.9, max_iter=300)
    # a random tiny decoder has a limited brightness range: put the boundary within its reach
    method.classifier = lambda x: 40 * (x.mean((1, 2, 3)) - 0.55)
    _, extras = method.generate_batch(bright_images())
    assert all(e["found"] and e["logit"] <= -2.19 for e in extras)  # -log(0.9 / 0.1) = -2.197

    method.target_confidence = 0.999  # -log(999) = -6.9: out of this decoder's reach
    _, extras = method.generate_batch(bright_images())
    assert not any(e["found"] for e in extras)


def test_rmsprop_also_finds_counterfactuals():
    _, extras = tiny_revise(distance_weight=0.1, optimizer="rmsprop", lr=0.01).generate_batch(bright_images())
    assert all(e["found"] for e in extras)


def test_without_a_flip_the_last_iterate_is_returned():
    cfs, extras = tiny_revise(max_iter=1).generate_batch(bright_images())
    assert not any(e["found"] for e in extras) and extras[0]["iteration"] is None
    assert cfs.shape == (2, 3, 16, 16)


def test_batch_and_single_images_give_the_same_result():
    x = bright_images(3)
    together, _ = tiny_revise(distance_weight=0.1, max_iter=30).generate_batch(x)
    alone = torch.cat([tiny_revise(distance_weight=0.1, max_iter=30).generate_batch(x[i:i + 1])[0]
                       for i in range(3)])
    assert torch.allclose(together, alone, atol=1e-4)


def test_settings_are_checked_and_found_by_name():
    assert load_method("revise", distance_weight=5.0).config()["distance_weight"] == 5.0
    with pytest.raises(ValueError):
        REVISE(distance_to="prototype")
    with pytest.raises(ValueError):
        REVISE(target_confidence=1.0)
    with pytest.raises(ValueError):
        REVISE(optimizer="sgd")


def test_missing_vae_names_the_training_command(tmp_path):
    ctx = SimpleNamespace(outputs_root=tmp_path, dataset="celeba", resolution=128, crop="center")
    classifier = torch.nn.Linear(1, 1)
    with pytest.raises(FileNotFoundError, match="train_autoencoder"):
        REVISE().setup(ctx, classifier, "cpu")


def save_tiny_vae(outputs_root, name):
    ae = Autoencoder(3, latent_dims=8, max_filters=16, resolution=16)
    meta = AutoencoderMeta(name=name, dataset="celeba", channels=3, cache_resolution=16, crop="center",
                           latent_shape=[8])
    save_autoencoder(ae, meta, outputs_root / "autoencoders" / "celeba" / name)


def test_the_only_vae_of_the_dataset_is_used(tmp_path):
    save_tiny_vae(tmp_path, "torch_vae_pretrained")
    (tmp_path / "autoencoders" / "celeba" / "vae_filters_0128_dims_0064.pth").write_bytes(b"")  # not a VAE folder
    method = REVISE()
    ctx = SimpleNamespace(outputs_root=tmp_path, dataset="celeba", resolution=128, crop="center")
    method.setup(ctx, torch.nn.Linear(1, 1), "cpu")
    assert method.config()["autoencoder"] == "torch_vae_pretrained" and method.resolution == 16


def test_several_vaes_need_a_choice(tmp_path):
    save_tiny_vae(tmp_path, "torch_vae")
    save_tiny_vae(tmp_path, "torch_vae_pretrained")
    with pytest.raises(ValueError, match="torch_vae, torch_vae_pretrained"):
        find_autoencoder(tmp_path, "celeba")
    assert REVISE(autoencoder="torch_vae").config()["autoencoder"] == "torch_vae"
