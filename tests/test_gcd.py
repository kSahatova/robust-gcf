"""GCD building blocks: DiffAE sampling, proxy and losses (CPU, no checkpoint needed)."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cf_methods.gcd.autoencoder import DiffusionAutoencoder
from cf_methods.gcd.diffae.model import BeatGANsAutoencConfig
from cf_methods.gcd.find_direction import (choose_direction, flip_rates, h_directions, run_selection, sample_shifts,
                                          search_directions, split_images)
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
        self.n_rendered = 0

    def encode(self, x):
        return torch.cat([x.mean((1, 2, 3))[:, None], torch.zeros(len(x), 3)], dim=1)

    def invert(self, x, semantic, steps):
        self.seen_sizes.append(x.shape[-1])
        return torch.zeros_like(x)

    def render(self, noise, semantic, steps):
        self.n_rendered += len(semantic)
        return semantic[:, 0].view(-1, 1, 1, 1).expand_as(noise).clamp(-1, 1)


def fake_gcd(image_size=8, **settings):
    method = GCD(n_step_sizes=11, max_step_size=1.0, render_batch_size=4, **settings)
    method.resolution = 8
    method._autoencoder = FakeAutoencoder(image_size)
    method.direction = torch.tensor([-1.0, 0.0, 0.0, 0.0])
    method.classifier = lambda x: 10 * x.mean((1, 2, 3))  # positive above 0
    method._lpips = lambda a, b: (a - b).abs().mean((1, 2, 3), keepdim=True)
    return method


def test_wrapper_line_search_by_loss():
    x = torch.full((2, 3, 8, 8), 0.45)
    cfs, extras = fake_gcd(selection="loss").generate_batch(x)
    assert cfs.shape == x.shape and len(extras) == 2
    assert extras[0]["smallest_flip_step"] == pytest.approx(0.5)
    assert extras[0]["step_size"] == pytest.approx(1.0)  # the logit dominates: lowest loss at the largest step
    assert extras[0]["logit_reconstruction"] == pytest.approx(4.5) and extras[0]["lpips_reconstruction"] < 1e-6

    _, extras = fake_gcd(selection="loss", lpips_weight=100.0).generate_batch(x)
    assert extras[0]["step_size"] == 0.0  # distance dominates: stay at the reconstruction


def test_first_flip_takes_the_smallest_step_past_the_margin():
    """Fake logit 10 * (0.45 - step): crosses 0 at step 0.45 and -1 at 0.55; grid spacing 0.1."""
    x = torch.full((1, 3, 8, 8), 0.45)
    cfs, extras = fake_gcd().generate_batch(x)
    assert extras[0]["smallest_flip_step"] == pytest.approx(0.5)  # on the grid
    assert 0.45 <= extras[0]["step_size"] <= 0.45 + 0.1 / 2 ** 6 + 1e-6  # refined by bisection
    assert extras[0]["logit"] <= 0 and cfs[0].mean() == pytest.approx(0.45 - extras[0]["step_size"], abs=1e-5)

    _, extras = fake_gcd(margin=1.0).generate_batch(x)
    assert 0.55 - 1e-6 <= extras[0]["step_size"] <= 0.55 + 0.1 / 2 ** 6 + 1e-6 and extras[0]["logit"] <= -1

    _, extras = fake_gcd(n_refine=0).generate_batch(x)
    assert extras[0]["step_size"] == pytest.approx(0.5)  # grid only


def test_first_flip_stops_the_grid_early_with_the_same_result():
    x = torch.full((1, 3, 8, 8), 0.45)  # first grid step past the flip: 0.5 (index 5 of 11)
    full, chunked = fake_gcd(grid_chunk=11), fake_gcd(grid_chunk=2)
    cf_full, extras_full = full.generate_batch(x)
    cf_chunked, extras_chunked = chunked.generate_batch(x)
    assert torch.equal(cf_full, cf_chunked) and extras_full == extras_chunked
    assert full._autoencoder.n_rendered == 11 + 6  # whole grid + 6 bisection renders
    assert chunked._autoencoder.n_rendered == 6 + 6  # chunks [0, .1] [.2, .3] [.4, .5], then bisection

    _, extras = fake_gcd(grid_chunk=2).generate_batch(torch.full((1, 3, 8, 8), 1.5))  # no flip
    assert extras[0]["step_size"] == pytest.approx(1.0)  # whole grid scanned, lowest logit


def test_wrapper_without_a_flip():
    _, extras = fake_gcd().generate_batch(torch.full((1, 3, 8, 8), 1.5))
    assert extras[0]["smallest_flip_step"] is None
    assert extras[0]["step_size"] == pytest.approx(1.0)  # first_flip falls back to the lowest logit
    with pytest.raises(ValueError):
        GCD(selection="smallest")


def test_gcd_is_found_by_name():
    method = load_method("gcd")
    assert isinstance(method, GCD) and method.config()["n_step_sizes"] == 128
    assert load_method("gcd", render_steps=20).config()["render_steps"] == 20


def test_sample_shifts_have_norms_up_to_the_radius():
    norms = sample_shifts(2000, 512, 4.0, "cpu").norm(dim=1)
    assert norms.max() <= 4.0 + 1e-4 and abs(norms.mean() - 2.0) < 0.15
    same_seed = [sample_shifts(5, 8, 1.0, "cpu", torch.Generator().manual_seed(3)) for _ in range(2)]
    assert torch.equal(*same_seed)


def test_split_images_is_seeded_and_disjoint():
    sources, selection, heldout = split_images(list(range(20)), 3, 10, seed=1)
    assert (len(sources), len(selection), len(heldout)) == (3, 10, 7)
    assert sorted(sources + selection + heldout) == list(range(20))
    assert split_images(list(range(20)), 3, 10, seed=1) == (sources, selection, heldout)


def test_direction_search_finds_the_known_direction_and_resumes(tmp_path):
    method = fake_gcd(lpips_weight=0.1)
    source = torch.full((1, 3, 8, 8), 0.2)
    known = torch.tensor([-1.0, 0.0, 0.0, 0.0])  # lowers the fake classifier's logit
    save_to = tmp_path / "source0.pt"
    settings = dict(n_samples=2048, radius=1.0, save_to=save_to, source_cache_index=7)
    first, _ = search_directions(method, source, n_iterations=1, **settings)
    directions, proxy = search_directions(method, source, n_iterations=2, **settings)  # continues
    assert directions.shape == (2, 4) and torch.equal(directions[0], first[0])
    assert nn.functional.cosine_similarity(directions[-1], known, dim=0) > 0.9
    saved = torch.load(save_to, weights_only=True)
    assert len(saved["shifts"]) == 4096 and saved["source_cache_index"] == 7
    uninterrupted, _ = search_directions(method, source, n_iterations=2, n_samples=2048, radius=1.0)
    assert torch.allclose(uninterrupted, directions, atol=1e-5)
    with pytest.raises(ValueError):
        search_directions(method, source, n_iterations=2, **{**settings, "source_cache_index": 8})


class QuadraticProxy(nn.Module):
    """logit = b . x + x^T diag(curvature) x / 2, with a constant LPIPS."""

    def __init__(self):
        super().__init__()
        self.b = nn.Parameter(torch.tensor([0.0, 1.0, 0.0, 0.0]))
        self.curvature = torch.tensor([0.1, -3.0, 2.0, 0.5])

    def forward(self, x):
        return x @ self.b + 0.5 * (x ** 2 * self.curvature).sum(1), torch.zeros(len(x))


def test_h_directions_by_eigenvalue_magnitude_signed_to_lower_the_logit():
    vectors, values = h_directions(QuadraticProxy(), 4, 2, max_step=1.0)
    assert torch.allclose(values, torch.tensor([-3.0, 2.0]))
    assert torch.allclose(vectors[0], torch.tensor([0.0, -1.0, 0.0, 0.0]))  # +e1 would raise the linear term
    assert torch.allclose(vectors[1].abs(), torch.tensor([0.0, 0.0, 1.0, 0.0]))


def test_selection_keeps_g_and_the_best_h_directions_and_resumes(tmp_path):
    method = fake_gcd()
    images = torch.linspace(0.2, 0.5, 6).view(-1, 1, 1, 1).expand(6, 3, 8, 8)  # fake logits 10 * (0.2 ... 0.5)
    semantic, noise = method.encode(images)
    directions = torch.tensor([[-1.0, 0, 0, 0],   # g: every image flips
                               [1.0, 0, 0, 0],    # g: none flips
                               [-0.1, 0, 0, 0],   # h: flips the images below 0.3 at step 3
                               [0.5, 0, 0, 0]])   # h: none flips
    is_g = torch.tensor([True, True, False, False])
    settings = dict(steps=torch.tensor([1.0, 3.0]), n_round1=4, n_keep_h=1, save_to=tmp_path / "selection.pt")
    logits, kept = run_selection(method, directions, is_g, semantic, noise, **settings)
    assert kept.tolist() == [True, True, True, False]
    assert not logits[:4].isnan().any() and logits[4:, 3].isnan().all()  # the dropped h-direction skips round 2
    assert torch.allclose(flip_rates(logits), torch.tensor([1.0, 0.0, 2 / 6, 0.0]))
    assert choose_direction(logits, kept) == 0

    method._autoencoder.n_rendered = 0
    again, _ = run_selection(method, directions, is_g, semantic, noise, **settings)
    assert method._autoencoder.n_rendered == 0 and torch.equal(again.nan_to_num(), logits.nan_to_num())


def test_wrapper_resizes_to_the_autoencoder_and_back():
    """CheXpert's DiffAE runs at 224 px while the method works at 128: here 16 and 8."""
    method = fake_gcd(image_size=16)
    x = torch.full((2, 1, 8, 8), 0.45)
    cfs, extras = method.generate_batch(x)
    assert method._autoencoder.seen_sizes == [16] and cfs.shape == x.shape
    assert extras[0]["smallest_flip_step"] == pytest.approx(0.5)
