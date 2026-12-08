"""HVAE (vendored VAEX): model glue, ported loss, training and CF generation on a tiny task (CPU)."""
import json

import pytest
import torch

from cf_methods.hvae import train as hvae_train
from cf_methods.hvae.losses import GaussianNLL, free_bits_kld
from cf_methods.hvae.model import build_vaex, hvae_dir, load_hvae, save_hvae, to_vaex
from cf_methods.hvae.vaex.data.structures import Inputs
from robust_gcf.cf import generate_cfs, load_cfs, load_method
from robust_gcf.core.paths import cache_dir, classifier_dir
from robust_gcf.core.schemas import ClassifierMeta, PreprocessSpec, TargetSpec
from robust_gcf.core.task import load_task
from robust_gcf.data.datasets import build_cache
from robust_gcf.data.evalset import build_evalset
from robust_gcf.data.raw import get_reader
from robust_gcf.models import build_classifier, save_classifier

# two stages: 33 -> 17 -> 9 px
TINY = {"x_dim": 33, "h_dims": [4, 8, 16], "k_dims": [3, 3], "strides": [2, 2], "paddings": [1, 1],
        "depths": [1, 1], "z_dims": [1, 2, 2]}
TINY_ARGS = [f"{k}={json.dumps(v).replace(' ', '')}" for k, v in TINY.items()]
SMILING = TargetSpec(name="celeba_smiling", dataset="celeba", column="Smiling",
                     positive_name="Smiling", negative_name="Not smiling")


def log_probs(n):
    return torch.log_softmax(torch.randn(n, 2), dim=1)


def test_default_model_runs_at_129_px():
    vaex = build_vaex(3)
    image = to_vaex(torch.rand(2, 3, 128, 128))
    outputs = vaex(Inputs(image, log_probs=log_probs(2)))
    assert image.shape[-1] == 129 and outputs.recon.shape == image.shape
    assert len(outputs.mu) == len(outputs.log_var) == 6 and len(outputs.prior_log_var) == 5


def test_settings_are_checked():
    with pytest.raises(ValueError, match="2\\^k"):
        build_vaex(3, x_dim=128)
    with pytest.raises(ValueError, match="unknown"):
        build_vaex(3, latent=4)


def test_save_and_load_give_the_same_model(tmp_path):
    vaex = build_vaex(1, **TINY).eval()
    save_hvae(vaex, tmp_path, extra={"task": "t"})
    loaded = load_hvae(tmp_path)
    x = torch.rand(2, 1, 33, 33)
    torch.manual_seed(0)
    before = vaex.generate_counterfactual(x, 0, 0.5).recon
    torch.manual_seed(0)
    after = loaded.generate_counterfactual(x, 0, 0.5).recon
    assert torch.equal(before, after) and not any(p.requires_grad for p in loaded.parameters())


def test_kl_is_zero_at_the_prior_and_free_bits_keep_a_floor():
    vaex = build_vaex(1, **TINY)
    outputs = vaex(Inputs(torch.rand(2, 1, 33, 33), log_probs=log_probs(2)))
    outputs.mu = [outputs.prior_mu] + [torch.zeros_like(m) for m in outputs.mu[1:]]
    outputs.log_var = [torch.zeros_like(v) for v in outputs.log_var[:1]] + \
                      [torch.zeros_like(v) for v in outputs.log_var[1:]]
    kld = free_bits_kld(outputs, freebits=1.0)
    assert kld["kld"].abs() < 1e-6 and kld["kld_fb"] > 0


def test_nll_variance_updates_only_with_gradients():
    nll = GaussianNLL((1, 2, 2), momentum=0.9)
    target = torch.zeros(4, 1, 2, 2)
    with torch.no_grad():
        nll(torch.full_like(target, 0.5), target)
    assert not nll.initialized  # validation before training leaves the estimate alone
    nll(torch.full_like(target, 0.5), target)
    assert torch.allclose(nll.variance, torch.full((1, 2, 2), 0.25))
    nll(torch.full_like(target, 1.0), target)
    assert torch.allclose(nll.variance, torch.full((1, 2, 2), 0.9 * 0.25 + 0.1 * 1.0))


@pytest.fixture
def ctx(celeba_root, tmp_path):
    data_root, outputs_root = tmp_path / "data", tmp_path / "outputs"
    build_cache(get_reader("celeba", celeba_root), cache_dir(data_root, "celeba", 64, "center"),
                64, "center", num_workers=2)
    preprocess = PreprocessSpec.default_for(3)
    # threshold close to 0: the untrained classifier predicts every image positive
    model = build_classifier("densenet121", preprocess, pretrained=False, threshold=0.01)
    meta = ClassifierMeta(target=SMILING, preprocess=preprocess, threshold=0.01, cache_resolution=64)
    save_classifier(model, meta, classifier_dir(outputs_root, "celeba", SMILING.name, "m0"))
    ctx = load_task(SMILING.name, outputs_root, data_root)
    build_evalset(ctx, n=3, min_confidence=0.5, split="train", num_workers=0, device="cpu")
    return ctx


def test_train_then_generate(ctx):
    out = hvae_train.main(["--task", ctx.name, "--outputs-root", str(ctx.outputs_root),
                           "--data-root", str(ctx.data_root), "--epochs", "1", "--batch-size", "4",
                           "--num-workers", "0", "--accelerator", "cpu", "--model", *TINY_ARGS])
    assert out == hvae_dir(ctx)
    config = json.loads((out / "config.json").read_text())
    assert config["vaex"]["x_dim"] == 33 and config["epochs_run"] == 1
    assert "val/psnr" in config["val"] and (out / "samples" / "epoch000.png").exists()
    assert {f"val/cf_success_r{r}" for r in ("1.0", "0.8", "0.6", "0.4")} <= set(config["val"])
    with pytest.raises(FileExistsError):
        hvae_train.main(["--task", ctx.name, "--outputs-root", str(ctx.outputs_root),
                         "--data-root", str(ctx.data_root), "--model", *TINY_ARGS])

    method = load_method("hvae", relaxation=0.6)
    cf_folder = generate_cfs(method, ctx, device="cpu")
    cfs, meta, cf_config = load_cfs(cf_folder)
    assert cfs.shape == (3, 3, 64, 64) and cfs.min() >= 0 and cfs.max() <= 1
    assert cf_config["method_config"]["relaxation"] == 0.6

    with pytest.raises(ValueError):
        load_method("hvae", relaxation=1.5)


def test_balanced_training_draws_both_classes_equally(ctx, monkeypatch):
    seen = {}
    original = hvae_train.BinaryTargetDataModule.train_dataloader

    def record(self):
        loader = original(self)
        seen["sampler"] = type(loader.sampler).__name__
        return loader

    monkeypatch.setattr(hvae_train.BinaryTargetDataModule, "train_dataloader", record)
    out = hvae_train.main(["--task", ctx.name, "--outputs-root", str(ctx.outputs_root),
                           "--data-root", str(ctx.data_root), "--epochs", "1", "--batch-size", "4",
                           "--num-workers", "0", "--accelerator", "cpu", "--balanced",
                           "--val-relaxations", "0.5", "--model", *TINY_ARGS])
    config = json.loads((out / "config.json").read_text())
    assert seen["sampler"] == "WeightedRandomSampler" and config["training"]["balanced"] is True
    assert "val/cf_success_r0.5" in config["val"]
