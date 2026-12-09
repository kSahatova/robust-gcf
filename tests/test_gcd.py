"""GCD building blocks: DiffAE sampling, proxy and losses (CPU, no checkpoint needed)."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cf_methods.gcd.autoencoder import DiffusionAutoencoder
from cf_methods.gcd.diffae.model import BeatGANsAutoencConfig
from cf_methods.gcd.find_direction import check_direction, sample_shifts, saved_source_index, search_directions
from cf_methods.gcd.losses import counterfactual_loss
from cf_methods.gcd.proxy import train_proxy
from cf_methods.gcd.wrapper import GCD
from robust_gcf.cf import load_method


class PerfectNetwork(nn.Module):
    """Predicts the exact noise for a data distribution holding the single image `x0`."""

    def __init__(self, x0):
        super().__init__()
        self.x0 = x0
        betas = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)
        self.alphas = torch.cumprod(1 - betas, dim=0)

    def forward(self, x, t, cond):
        alpha = self.alphas[t].view(-1, 1, 1, 1)
        return SimpleNamespace(pred=((x - alpha.sqrt() * self.x0) / (1 - alpha).sqrt()).float())


def test_ddim_recovers_the_image():
    x0 = torch.rand(2, 3, 8, 8) * 1.6 - 0.8
    autoencoder = DiffusionAutoencoder(PerfectNetwork(x0), image_size=8)
    assert torch.allclose(autoencoder.render(torch.randn(2, 3, 8, 8), None, steps=50), x0, atol=1e-4)
    noise = autoencoder.invert(x0, None, steps=50)
    assert torch.allclose(autoencoder.render(noise, None, steps=50), x0, atol=1e-4)
    with pytest.raises(ValueError):
        autoencoder.render(noise, None, steps=300)


def test_network_shapes_and_determinism():
    config = BeatGANsAutoencConfig(image_size=32, model_channels=32, channel_mult=(1, 2),
                                   enc_channel_mult=(1, 2, 2), enc_pool="adaptivenonzero",
                                   resnet_two_cond=True, num_res_blocks=1, enc_num_res_block=1)
    autoencoder = DiffusionAutoencoder(config.make_model(), config.image_size)
    x = torch.rand(2, 3, 32, 32) * 2 - 1
    semantic = autoencoder.encode(x)
    noise = autoencoder.invert(x, semantic, steps=10)
    first, second = (autoencoder.render(noise, semantic, steps=10) for _ in range(2))
    assert semantic.shape == (2, 512) and noise.shape == first.shape == x.shape
    assert torch.equal(first, second) and first.abs().max() <= 1 + 1e-4
    assert not any(p.requires_grad for p in autoencoder.parameters())


def test_proxy_learns_and_its_gradient_gives_the_direction():
    torch.manual_seed(0)
    true_direction = nn.functional.normalize(torch.randn(16), dim=0)
    latents = torch.randn(2048, 16) * 0.5
    logits = 4 * latents @ true_direction
    lpips = latents.norm(dim=1).clamp(max=4) / 10
    proxy = train_proxy(latents, logits, lpips, max_epochs=200)

    predicted_logits, predicted_lpips = proxy(latents)
    assert (predicted_logits - logits).pow(2).mean() < 0.1 * logits.var()
    assert 0 <= predicted_lpips.min() and predicted_lpips.max() <= 1

    latent = torch.zeros(1, 16, requires_grad=True)
    gradient = torch.autograd.grad(counterfactual_loss(*proxy(latent)).sum(), latent)[0][0]
    assert nn.functional.cosine_similarity(gradient, true_direction, dim=0) > 0.9


class FakeAutoencoder:
    """Renders a constant image whose value is the first semantic entry."""

    def __init__(self, image_size=8):
        self.image_size = image_size
        self.seen_sizes = []

    def encode(self, x):
        return torch.cat([x.mean((1, 2, 3))[:, None], torch.zeros(len(x), 3)], dim=1)

    def invert(self, x, semantic, steps):
        self.seen_sizes.append(x.shape[-1])
        return torch.zeros_like(x)

    def render(self, noise, semantic, steps):
        return semantic[:, 0].view(-1, 1, 1, 1).expand_as(noise).clamp(-1, 1)


def fake_gcd(image_size=8, **settings):
    method = GCD(n_step_sizes=11, max_step_size=1.0, render_batch_size=4, **settings)
    method.resolution = 8
    method._autoencoder = FakeAutoencoder(image_size)
    method.direction = torch.tensor([-1.0, 0.0, 0.0, 0.0])
    method.classifier = lambda x: 10 * x.mean((1, 2, 3))  # positive above 0
    method._lpips = lambda a, b: (a - b).abs().mean((1, 2, 3), keepdim=True)
    return method


def test_wrapper_line_search():
    x = torch.full((2, 3, 8, 8), 0.45)
    cfs, extras = fake_gcd().generate_batch(x)
    assert cfs.shape == x.shape and len(extras) == 2
    assert extras[0]["smallest_flip_step"] == pytest.approx(0.5)
    assert extras[0]["step_size"] == pytest.approx(1.0)  # the logit dominates: lowest loss at the largest step
    assert extras[0]["logit_reconstruction"] == pytest.approx(4.5) and extras[0]["lpips_reconstruction"] < 1e-6

    _, extras = fake_gcd(lpips_weight=100.0).generate_batch(x)
    assert extras[0]["step_size"] == 0.0  # distance dominates: stay at the reconstruction


def test_wrapper_without_a_flip():
    _, extras = fake_gcd().generate_batch(torch.full((1, 3, 8, 8), 1.5))
    assert extras[0]["smallest_flip_step"] is None


def test_gcd_is_found_by_name():
    method = load_method("gcd")
    assert isinstance(method, GCD) and method.config()["n_step_sizes"] == 128
    assert load_method("gcd", render_steps=20).config()["render_steps"] == 20


def test_sample_shifts_have_norms_up_to_the_radius():
    norms = sample_shifts(2000, 512, 4.0, "cpu").norm(dim=1)
    assert norms.max() <= 4.0 + 1e-4 and abs(norms.mean() - 2.0) < 0.15


def test_direction_search_finds_the_known_direction(tmp_path):
    torch.manual_seed(0)
    method = fake_gcd(lpips_weight=0.1)
    source = torch.full((1, 3, 8, 8), 0.2)
    directions = search_directions(method, source, n_iterations=2, n_samples=2048, radius=1.0,
                                   save_to=tmp_path / "search.pt", source_cache_index=7)
    known = torch.tensor([-1.0, 0.0, 0.0, 0.0])  # lowers the fake classifier's logit
    assert directions.shape == (2, 4)
    assert nn.functional.cosine_similarity(directions[-1], known, dim=0) > 0.9
    saved = torch.load(tmp_path / "search.pt", weights_only=True)
    assert len(saved["shifts"]) == 4096 and torch.equal(saved["directions"], directions)
    assert saved_source_index(saved, tmp_path / "unused.json") == 7


def test_saved_source_index_of_an_older_search(tmp_path):
    (tmp_path / "direction.json").write_text('{"source": {"cache_index": 5}}')
    assert saved_source_index({"directions": None}, tmp_path / "direction.json") == 5


def test_check_direction_reports_flips():
    method, known = fake_gcd(), torch.tensor([-1.0, 0.0, 0.0, 0.0])
    images = torch.full((2, 3, 8, 8), 0.45)
    summary, per_image = check_direction(method, known, images)
    assert summary["flip_rate"] == 1.0 and len(per_image) == 2
    assert summary["mean_smallest_flip_step"] == pytest.approx(0.5)
    summary, _ = check_direction(method, -known, images)
    assert summary["flip_rate"] == 0.0 and summary["mean_smallest_flip_step"] is None


def test_wrapper_resizes_to_the_autoencoder_and_back():
    """CheXpert's DiffAE runs at 224 px while the method works at 128: here 16 and 8."""
    method = fake_gcd(image_size=16)
    x = torch.full((2, 1, 8, 8), 0.45)
    cfs, extras = method.generate_batch(x)
    assert method._autoencoder.seen_sizes == [16] and cfs.shape == x.shape
    assert extras[0]["smallest_flip_step"] == pytest.approx(0.5)
