"""DiME on a tiny random UNet with a brightness classifier (CPU, no checkpoint or VGG download)."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import cf_methods.dime.wrapper as dime
from cf_methods.dime.wrapper import DiME
from robust_gcf.cf import load_method

TINY = dict(dime.MODEL_FLAGS, image_size=32, num_channels=32, num_res_blocks=1, attention_resolutions="8",
            channel_mult="1,2", diffusion_steps=100)


class Brightness(nn.Module):
    """Logit falls with the image's brightness: positive when bright. Input in [-1, 1]."""

    def __init__(self, threshold=0.0):
        super().__init__()
        self.threshold = threshold
        self.unused = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return (40 * (x.mean((1, 2, 3)) - self.threshold)).view(-1, 1)


def tiny_dime(monkeypatch, classifier=None, **settings):
    monkeypatch.setattr(dime, "MODEL_FLAGS", TINY)
    torch.manual_seed(0)
    method = DiME(**{"start_step": 3, "timestep_respacing": 10, "perceptual_weight": 0.0, **settings})
    state = method.create_model()[0].state_dict()
    method.load_models(state, classifier or Brightness(), "cpu")
    return method


def bright_images(n=2):
    return torch.full((n, 3, 32, 32), 0.3) + 0.05 * torch.rand(n, 3, 32, 32)


def test_counterfactuals_have_the_input_shape_and_range(monkeypatch):
    x = bright_images()
    cfs, extras = tiny_dime(monkeypatch).generate_batch(x)
    assert cfs.shape == x.shape and cfs.min() >= -1 and cfs.max() <= 1
    assert len(extras) == 2 and all(set(e) == {"found", "classifier_scale"} for e in extras)


def test_scale_is_recorded_for_flipped_images_only(monkeypatch):
    # a threshold the random decoder reaches easily (images near 0 come back near 0)
    method = tiny_dime(monkeypatch, classifier=Brightness(threshold=0.2), classifier_scales=[8, 15])
    cfs, extras = method.generate_batch(bright_images())
    logits = method.classifier(cfs)
    for logit, e in zip(logits, extras):
        assert e["found"] == (logit <= 0) and (e["classifier_scale"] in (8.0, 15.0)) == e["found"]


def test_same_seed_gives_the_same_counterfactuals(monkeypatch):
    method = tiny_dime(monkeypatch)
    torch.manual_seed(1)
    first, _ = method.generate_batch(bright_images())
    torch.manual_seed(1)
    second, _ = method.generate_batch(bright_images())
    assert torch.equal(first, second)


def test_settings_are_checked_and_found_by_name():
    method = load_method("dime", classifier_scales="8,10")
    assert method.config()["classifier_scales"] == [8.0, 10.0] and method.config()["start_step"] == 60
    with pytest.raises(ValueError):
        DiME(start_step=0)
    with pytest.raises(ValueError):
        DiME(classifier_scales=[])


def test_setup_needs_celeba_and_the_checkpoint(tmp_path):
    with pytest.raises(NotImplementedError):
        DiME().setup(SimpleNamespace(dataset="chestmnist", data_root=tmp_path), Brightness(), "cpu")
    with pytest.raises(FileNotFoundError, match="ddpm-celeba.pt"):
        DiME().setup(SimpleNamespace(dataset="celeba", data_root=tmp_path), Brightness(), "cpu")
