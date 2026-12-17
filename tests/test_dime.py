"""DiME on a tiny random UNet with a brightness classifier (CPU, no checkpoint or VGG download)."""
import json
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


def tiny_dime(monkeypatch, classifier=None, n_channels=3, **settings):
    monkeypatch.setattr(dime, "MODEL_FLAGS", TINY)
    torch.manual_seed(0)
    method = DiME(**{"start_step": 3, "timestep_respacing": 10, "perceptual_weight": 0.0, **settings})
    state = method.create_model(n_channels)[0].state_dict()
    method.load_models(state, classifier or Brightness(), "cpu")
    return method


def bright_images(n=2, n_channels=3):
    return torch.full((n, n_channels, 32, 32), 0.3) + 0.05 * torch.rand(n, n_channels, 32, 32)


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


def test_setup_needs_the_released_or_the_trained_ddpm(tmp_path):
    """CelebA: DiME's release, shared by the tasks; other datasets: ours, in dime/{task}/{variant}/."""
    def ctx(dataset):
        return SimpleNamespace(dataset=dataset, name=f"{dataset}_task", variant="m0", outputs_root=tmp_path)
    with pytest.raises(FileNotFoundError, match="ddpm-celeba.pt.*download"):
        DiME().setup(ctx("celeba"), Brightness(), "cpu")
    with pytest.raises(FileNotFoundError, match=r"chestmnist_task.m0.ddpm\.pt.*train_ddpm.*--export"):
        DiME().setup(ctx("chestmnist"), Brightness(), "cpu")


def test_grayscale_counterfactuals_from_a_one_channel_checkpoint(monkeypatch):
    """The UNet takes its channels from the checkpoint, so a ChestMNIST DDPM gives 1-channel CFs."""
    method = tiny_dime(monkeypatch, n_channels=1)
    assert method._model.in_channels == 1
    x = bright_images(n_channels=1)
    cfs, _ = method.generate_batch(x)
    assert cfs.shape == x.shape


def test_perceptual_normalizer_turns_gray_into_three_channels():
    """DiME's VGG input: ImageNet normalisation broadcasts a gray image to 3 channels, as a gray
    image repeated 3 times would give. So the perceptual loss needs no change for ChestMNIST."""
    from cf_methods.dime.core.sample_utils import Normalizer
    normalizer = Normalizer(nn.Identity())
    gray = torch.rand(2, 1, 8, 8) * 2 - 1
    assert torch.allclose(normalizer(gray), normalizer(gray.repeat(1, 3, 1, 1)))


# ---------------------------------------------------------------- DDPM training (train_ddpm.py)

def test_ddpm_for_grayscale_trains_and_samples():
    """A 1-channel DDPM of DiME's layout: finite hybrid loss, a gradient step, EMA, and samples."""
    import copy

    from cf_methods.dime.ddpm import build_ddpm
    from cf_methods.dime.train_ddpm import training_step, update_ema
    torch.manual_seed(0)
    model, diffusion = build_ddpm(1, TINY)
    losses = training_step(model, diffusion, torch.rand(2, 1, 32, 32) * 2 - 1)
    assert set(losses) == {"loss", "mse", "vb"} and torch.isfinite(losses["loss"])
    ema = copy.deepcopy(model)
    losses["loss"].backward()
    torch.optim.AdamW(model.parameters(), lr=1e-3).step()
    update_ema(ema, model, rate=0.5)
    first = lambda m: next(m.parameters())
    assert not torch.equal(first(ema), first(model))
    _, sampler = build_ddpm(1, TINY, timestep_respacing="5")
    assert sampler.p_sample_loop(ema, (2, 1, 32, 32), device="cpu").shape == (2, 1, 32, 32)


def test_ddpm_with_three_channels_matches_dimes_model():
    """build_ddpm(3) has the state-dict layout of guided-diffusion's create_model, so DiME's
    checkpoints load into it."""
    from cf_methods.dime.core.script_util import create_model
    from cf_methods.dime.ddpm import build_ddpm, input_channels
    ours, _ = build_ddpm(3, TINY)
    keys = ("image_size", "num_channels", "num_res_blocks", "channel_mult", "learn_sigma", "attention_resolutions",
            "num_heads", "use_scale_shift_norm", "resblock_updown")
    theirs = create_model(**{k: TINY[k] for k in keys})
    ours.load_state_dict(theirs.state_dict())  # strict: raises on any difference
    assert input_channels(theirs.state_dict()) == 3


@pytest.mark.parametrize("balanced", [False, True])
def test_train_ddpm_runs_natural_and_balanced(celeba_root, tmp_path, monkeypatch, balanced):
    """A few steps of train_ddpm.train on a tiny 64 px task; --balanced loads the task's labelled
    images through a class-balanced sampler, and a resume cannot switch it."""
    from cf_methods.dime import ddpm, train_ddpm
    from robust_gcf.core.paths import cache_dir, classifier_dir
    from robust_gcf.core.schemas import ClassifierMeta, PreprocessSpec, TargetSpec
    from robust_gcf.data.datasets import build_cache
    from robust_gcf.data.raw import get_reader
    from robust_gcf.models import build_classifier, save_classifier

    data_root, outputs_root = tmp_path / "data", tmp_path / "outputs"
    build_cache(get_reader("celeba", celeba_root), cache_dir(data_root, "celeba", 64, "center"), 64, "center",
                num_workers=0)
    target = TargetSpec(name="celeba_smiling", dataset="celeba", column="Smiling",
                        positive_name="Smiling", negative_name="Not smiling")
    preprocess = PreprocessSpec.default_for(3)
    save_classifier(build_classifier("densenet121", preprocess, pretrained=False, threshold=0.5),
                    ClassifierMeta(target=target, preprocess=preprocess, threshold=0.5, cache_resolution=64),
                    classifier_dir(outputs_root, "celeba", target.name, "m0"))
    tiny = dict(TINY, image_size=64, channel_mult="1,2")
    monkeypatch.setattr(ddpm, "MODEL_FLAGS", tiny)
    monkeypatch.setattr(train_ddpm, "MODEL_FLAGS", tiny)
    samplers = []
    original = train_ddpm.batches
    monkeypatch.setattr(train_ddpm, "batches", lambda loader: samplers.append(type(loader.sampler).__name__)
                        or original(loader))

    args = ["--task", target.name, "--outputs-root", str(outputs_root), "--data-root", str(data_root),
            "--batch-size", "2", "--num-workers", "0", "--device", "cpu", "--log-every", "1",
            "--sample-every", "0"] + (["--balanced"] if balanced else [])
    final = train_ddpm.main([*args, "--max-steps", "2"])
    assert final == outputs_root / "dime" / "celeba_smiling" / "m0" / "ddpm.pt" and final.exists()
    assert json.loads((final.parent / "config.json").read_text())["step"] == 2
    assert samplers == ["WeightedRandomSampler" if balanced else "RandomSampler"]
    train_log = (outputs_root / "dime" / "celeba" / "train.log").read_text(encoding="utf-8")
    assert ("class-balanced by celeba_smiling" in train_log) == balanced
    switched = [a for a in args if a != "--balanced"] + ([] if balanced else ["--balanced"])
    with pytest.raises(ValueError, match="balanced"):
        train_ddpm.main([*switched, "--max-steps", "3", "--resume"])


def test_export_writes_the_chosen_weights_of_a_checkpoint(tmp_path):
    """--export: a stopped run's EMA or model weights become the file the wrapper loads."""
    from cf_methods.dime.train_ddpm import export_weights

    checkpoint, final = tmp_path / "checkpoint.pt", tmp_path / "chestmnist_effusion" / "m0" / "ddpm.pt"
    torch.save({"model": {"w": torch.ones(2)}, "ema": {"w": torch.zeros(2)}, "optimizer": {}, "step": 7}, checkpoint)
    export_weights(checkpoint, final, "model")
    assert torch.equal(torch.load(final, weights_only=True)["w"], torch.ones(2))
    assert json.loads((final.parent / "config.json").read_text()) == {
        "weights": "model", "step": 7, "checkpoint": checkpoint.as_posix()}
    with pytest.raises(FileExistsError):
        export_weights(checkpoint, final, "ema")
    export_weights(checkpoint, final, "ema", overwrite=True)
    assert torch.equal(torch.load(final, weights_only=True)["w"], torch.zeros(2))


def test_a_training_checkpoint_is_refused_with_a_hint():
    from cf_methods.dime.ddpm import input_channels

    with pytest.raises(ValueError, match="--export"):
        input_channels({"model": {}, "ema": {}, "optimizer": {}, "step": 7})
