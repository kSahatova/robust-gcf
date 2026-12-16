"""COIN: networks, losses, training and CF generation on a tiny task (CPU)."""
import json

import pytest
import torch

from cf_methods.coin import train as coin_train
from cf_methods.coin.model import (IDENTITY, INPAINT, build_discriminator, build_explainer, coin_dir, condition_of,
                                   load_coin, save_coin)
from cf_methods.coin.train import kl_divergence, tv_loss
from robust_gcf.cf import generate_cfs, load_cfs, load_method
from robust_gcf.core.paths import cache_dir, classifier_dir
from robust_gcf.core.schemas import ClassifierMeta, PreprocessSpec, TargetSpec
from robust_gcf.core.task import load_task
from robust_gcf.data.datasets import build_cache
from robust_gcf.data.evalset import build_evalset
from robust_gcf.data.raw import get_reader
from robust_gcf.models import build_classifier, save_classifier

TINY = {"channels": [4, 8, 8, 16, 16]}
TINY_ARGS = [f"{k}={json.dumps(v).replace(' ', '')}" for k, v in TINY.items()]
SMILING = TargetSpec(name="celeba_smiling", dataset="celeba", column="Smiling",
                     positive_name="Smiling", negative_name="Not smiling")


def conditions(*values):
    return torch.tensor(values, dtype=torch.long)


def test_default_networks_run_at_128_px():
    x = torch.rand(2, 3, 128, 128) * 2 - 1
    explainer, discriminator = build_explainer(3), build_discriminator(3)
    out = explainer(x, conditions(INPAINT, IDENTITY))
    assert out.shape == x.shape and out.min() >= -1 and out.max() <= 1
    assert discriminator(out, conditions(IDENTITY, IDENTITY)).shape == (2, 1)


def test_settings_are_checked():
    with pytest.raises(ValueError, match="unknown"):
        build_explainer(1, latent=4)
    with pytest.raises(ValueError, match="skip_connections"):
        build_explainer(1, channels=[4, 8], skip_connections=[2])


def test_condition_is_the_bin_of_m0s_probability():
    assert condition_of(torch.tensor([0.1, 0.5, 0.9])).tolist() == [IDENTITY, INPAINT, INPAINT]


def test_condition_changes_the_output():
    explainer = build_explainer(1, **TINY).eval()
    with torch.no_grad():
        explainer.generator[0].norm1.embed.weight[INPAINT].add_(1.0)
        x = torch.rand(1, 1, 32, 32) * 2 - 1
        assert not torch.allclose(explainer(x, conditions(INPAINT)), explainer(x, conditions(IDENTITY)))


def test_save_and_load_give_the_same_model(tmp_path):
    explainer = build_explainer(1, **TINY).eval()
    save_coin(explainer, tmp_path, extra={"task": "t"})
    loaded = load_coin(tmp_path)
    x = torch.rand(2, 1, 32, 32) * 2 - 1
    with torch.no_grad():
        assert torch.equal(explainer(x, conditions(1, 0)), loaded(x, conditions(1, 0)))
        assert torch.equal(loaded(x, conditions(1, 0)), loaded(x, conditions(1, 0)))  # eval: no power iteration
    assert not any(p.requires_grad for p in loaded.parameters())


def test_kl_and_tv_are_zero_when_nothing_differs():
    p = torch.tensor([0.2, 0.7])
    assert kl_divergence(p, p).abs() < 1e-6 and kl_divergence(p, 1 - p) > 0
    assert tv_loss(torch.ones(2, 1, 4, 4)) == 0 and tv_loss(torch.rand(2, 1, 4, 4)) > 0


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
    args = ["--task", ctx.name, "--outputs-root", str(ctx.outputs_root), "--data-root", str(ctx.data_root),
            "--model", *TINY_ARGS]
    out = coin_train.main([*args, "--epochs", "1", "--batch-size", "4", "--num-workers", "0",
                           "--accelerator", "cpu", "--gen-update-freq", "1"])
    assert out == coin_dir(ctx)
    config = json.loads((out / "config.json").read_text())
    assert config["explainer"]["channels"] == TINY["channels"] and config["epochs_run"] == 1
    assert {"val/g_loss", "val/d_loss", "val/identity_l1", "val/cf_success"} <= set(config["val"])
    assert (out / "samples" / "epoch000.png").exists() and (out / "lightning" / "last.ckpt").exists()
    train_log = (out / "train.log").read_text(encoding="utf-8")
    assert "epoch 1 of 1 done" in train_log and "cf_success" in train_log and "saved to" in train_log
    with pytest.raises(FileExistsError):
        coin_train.main(args)

    cf_folder = generate_cfs(load_method("coin"), ctx, device="cpu")
    cfs, meta, cf_config = load_cfs(cf_folder)
    assert cfs.shape == (3, 3, 64, 64) and cfs.min() >= 0 and cfs.max() <= 1
    assert cf_config["method"] == "coin"


def test_balanced_training_draws_both_classes_equally(ctx, monkeypatch):
    seen = {}
    original = coin_train.BinaryTargetDataModule.train_dataloader

    def record(self):
        loader = original(self)
        seen["sampler"] = type(loader.sampler).__name__
        return loader

    monkeypatch.setattr(coin_train.BinaryTargetDataModule, "train_dataloader", record)
    out = coin_train.main(["--task", ctx.name, "--outputs-root", str(ctx.outputs_root),
                           "--data-root", str(ctx.data_root), "--epochs", "1", "--batch-size", "4",
                           "--num-workers", "0", "--accelerator", "cpu", "--balanced", "--model", *TINY_ARGS])
    config = json.loads((out / "config.json").read_text())
    assert seen["sampler"] == "WeightedRandomSampler" and config["training"]["balanced"] is True


def test_lr_follows_the_epoch_and_the_current_settings_after_resume(ctx):
    """lr * decay^epoch at every epoch; a resume with another --lr uses it, not the checkpoint's."""
    args = ["--task", ctx.name, "--outputs-root", str(ctx.outputs_root), "--data-root", str(ctx.data_root),
            "--batch-size", "4", "--num-workers", "0", "--accelerator", "cpu", "--model", *TINY_ARGS]
    out = coin_train.main([*args, "--epochs", "2", "--lr", "1e-3", "--lr-decay", "0.5"])
    coin_train.main([*args, "--epochs", "3", "--lr", "4e-4", "--lr-decay", "0.5", "--resume", "--overwrite"])
    train_log = (out / "train.log").read_text(encoding="utf-8")
    assert "epoch 1 of 2 done" in train_log and "at lr 0.001:" in train_log
    assert "epoch 2 of 2 done" in train_log and "at lr 0.0005:" in train_log
    assert "epoch 3 of 3 done" in train_log and "at lr 0.0001:" in train_log  # 4e-4 * 0.5^2
    ckpt = torch.load(out / "lightning" / "last.ckpt", map_location="cpu", weights_only=False)
    assert all(group["lr"] == pytest.approx(1e-4) for state in ckpt["optimizer_states"]
               for group in state["param_groups"])
