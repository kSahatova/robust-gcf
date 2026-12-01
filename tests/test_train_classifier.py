"""End-to-end classifier training on the tiny synthetic datasets (CPU, 1 epoch)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from robust_gcf.core.schemas import ClassifierMeta
from robust_gcf.data.datasets import ImageCache, make_split_dataset
from robust_gcf.models import load_classifier
from robust_gcf.training.lit_classifier import binary_metrics
from robust_gcf.training.train_classifier import train

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _cfg(task, raw_root, tmp_path, extra=()):
    overrides = [
        f"task={task}",
        f"paths.data_root={tmp_path / 'data'}",
        f"paths.outputs_root={tmp_path / 'outputs'}",
        f"dataset.raw_root={raw_root}",
        "dataset.cache_resolution=64",
        "model.pretrained=false",
        "train.max_epochs=1",
        "train.batch_size=4",
        "train.eval_batch_size=8",
        "train.num_workers=0",
        "train.accelerator=cpu",
        *extra,
    ]
    with initialize_config_dir(config_dir=str(CONFIGS), version_base="1.3"):
        return compose("classifier", overrides=overrides)


@pytest.mark.parametrize("task,raw,method", [("celeba_young", "celeba_root", "youden"),
                                             ("chestmnist_effusion", "chest_root", "fixed")])
def test_train_end_to_end(task, raw, method, request, tmp_path):
    cfg = _cfg(task, request.getfixturevalue(raw), tmp_path)
    out = train(cfg)

    assert out == tmp_path / "outputs" / "classifiers" / cfg.dataset.name / task / "m0"
    for f in ("model.pt", "meta.json", "metrics.json", "config.yaml", "lightning/best.ckpt",
              "logs/metrics.csv"):
        assert (out / f).exists(), f

    meta = ClassifierMeta.load(out / "meta.json")
    metrics = json.loads((out / "metrics.json").read_text())
    assert meta.threshold_method == metrics["threshold_method"] == method
    assert meta.threshold == pytest.approx(metrics["threshold"])
    if method == "fixed":
        assert meta.threshold == 0.5
        assert meta.pos_weight == pytest.approx(metrics["training"]["train_n_neg"] / metrics["training"]["train_n_pos"])
    else:
        assert meta.pos_weight is None
    assert meta.preprocess.channels == cfg.dataset.channels and meta.variant == "m0"

    # saved classifier reproduces the reported test metrics
    model = load_classifier(out)
    cache = ImageCache(next((tmp_path / "data" / "cache" / cfg.dataset.name).iterdir()))
    ds = make_split_dataset(cache, meta.target, "test")
    x = torch.stack([ds[i]["image"] for i in range(len(ds))])
    with torch.no_grad():
        p = model.predict_proba(x)
    m = binary_metrics(p, ds.labels, meta.threshold)
    assert m["accuracy"] == pytest.approx(metrics["test"]["accuracy"])
    assert np.isclose(m["auroc"], metrics["test"]["auroc"], atol=1e-6)

    with pytest.raises(FileExistsError):  # no silent overwrite
        train(cfg)


def test_epochs_shortcut(chest_root, tmp_path):
    import yaml

    assert _cfg("chestmnist_effusion", chest_root, tmp_path).epochs is None  # default: train/default.yaml
    cfg = _cfg("chestmnist_effusion", chest_root, tmp_path, ["epochs=2", "train.early_stopping_patience=5"])
    out = train(cfg)
    saved = yaml.safe_load((out / "config.yaml").read_text())
    assert saved["train"]["max_epochs"] == 2  # the epochs actually used are recorded
    assert json.loads((out / "metrics.json").read_text())["training"]["epochs_run"] == 2


def test_e2_variant_names(celeba_root, tmp_path):
    cfg = _cfg("celeba_smiling", celeba_root, tmp_path, ["variant=subsample", "seed=3"])
    assert cfg.variant.name == "subsample0.8_seed3" and cfg.variant.subsample_seed == 3
    cfg = _cfg("celeba_smiling", celeba_root, tmp_path, ["variant=seed", "seed=2"])
    assert cfg.variant.name == "seed_2" and cfg.variant.train_subsample is None


def test_binary_metrics():
    m = binary_metrics([0.9, 0.8, 0.3, 0.2], [1, 0, 1, 0], threshold=0.5)
    assert m["accuracy"] == 0.5 and m["tpr"] == 0.5 and m["tnr"] == 0.5 and m["auroc"] == 0.75
    assert np.isnan(binary_metrics([0.9, 0.1], [1, 1])["auroc"])
