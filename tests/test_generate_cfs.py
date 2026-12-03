"""Generating and evaluating CFs on a tiny synthetic CelebA task with an untrained classifier."""
import json
import logging
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from robust_gcf.cf import CFMethod, cf_dir, evaluate_cfs, generate_cfs, load_cfs, load_method, summarize
from robust_gcf.core.logs import ColorFormatter, setup_logging
from robust_gcf.core.paths import cache_dir, classifier_dir
from robust_gcf.core.schemas import ClassifierMeta, PreprocessSpec, TargetSpec
from robust_gcf.core.task import load_task
from robust_gcf.data.datasets import build_cache
from robust_gcf.data.evalset import build_evalset, load_evalset
from robust_gcf.data.raw import get_reader
from robust_gcf.models import build_classifier, save_classifier

SMILING = TargetSpec(name="celeba_smiling", dataset="celeba", column="Smiling",
                     positive_name="Smiling", negative_name="Not smiling")
RESOLUTION, N_IMAGES = 64, 4


@pytest.fixture
def ctx(celeba_root, tmp_path):
    data_root, outputs_root = tmp_path / "data", tmp_path / "outputs"
    for resolution in (RESOLUTION, 32):
        build_cache(get_reader("celeba", celeba_root), cache_dir(data_root, "celeba", resolution, "center"),
                    resolution, "center", num_workers=2)
    # threshold close to 0: the untrained classifier predicts every image positive
    preprocess = PreprocessSpec.default_for(3)
    model = build_classifier("densenet121", preprocess, pretrained=False, threshold=0.01)
    meta = ClassifierMeta(target=SMILING, preprocess=preprocess, threshold=0.01, cache_resolution=RESOLUTION)
    save_classifier(model, meta, classifier_dir(outputs_root, "celeba", SMILING.name, "m0"))

    ctx = load_task(SMILING.name, outputs_root, data_root)
    build_evalset(ctx, n=N_IMAGES, min_confidence=0.5, split="train", num_workers=0, device="cpu")
    return ctx


class Identity(CFMethod):
    name = "identity"

    def generate_batch(self, x):
        return x


class SmallMinusOneOne(CFMethod):
    """Identity at another resolution and value range; records what it was given."""
    name = "small"
    value_range, two_class, resolution = "-11", True, 32

    def generate_batch(self, x):
        self._input_min, self._input_shape = x.min().item(), tuple(x.shape)
        self._logits_shape = tuple(self.classifier(x).shape)
        return x, [{"noise": torch.rand(()).item()} for _ in x]


def test_identity_returns_the_factuals(ctx, caplog):
    with caplog.at_level(logging.INFO, logger="robust_gcf.cf.generate"):
        out = generate_cfs(Identity(), ctx, batch_size=3, device="cpu")  # last batch is smaller
    assert [m.split(":")[0] for m in caplog.messages if m.startswith("images")] == ["images 1-3 of 4", "images 4-4 of 4"]
    assert caplog.messages[-1].startswith("done in")
    assert out == ctx.outputs_root / "cfs" / "celeba" / SMILING.name / "clean" / "identity"
    cfs, meta = np.load(out / "cfs.npy"), pd.read_parquet(out / "meta.parquet")
    assert np.array_equal(cfs, load_evalset(ctx).tensor().numpy())
    assert meta["eval_id"].tolist() == list(range(N_IMAGES))
    assert np.allclose(meta["p_cf"], meta["p_factual"]) and not meta["success"].any()
    assert json.loads((out / "config.json").read_text())["validity"] == 0.0
    with pytest.raises(FileExistsError):
        generate_cfs(Identity(), ctx, device="cpu")


def test_method_conventions_and_seeding(ctx):
    method = SmallMinusOneOne()
    out = generate_cfs(method, ctx, seed=1, batch_size=2, device="cpu")
    assert method._input_shape == (2, 3, 32, 32) and method._input_min < 0
    assert method._logits_shape == (2, 2)
    cfs = np.load(out / "cfs.npy")
    assert cfs.shape == (N_IMAGES, 3, RESOLUTION, RESOLUTION) and cfs.min() >= 0 and cfs.max() <= 1

    extras = pd.read_parquet(out / "meta.parquet")["extras"].tolist()
    generate_cfs(method, ctx, seed=1, batch_size=2, device="cpu", overwrite=True)
    assert pd.read_parquet(out / "meta.parquet")["extras"].tolist() == extras


def test_success_means_p_cf_below_the_threshold(ctx):
    out = generate_cfs(Identity(), replace(ctx, threshold=0.999), device="cpu")
    assert pd.read_parquet(out / "meta.parquet")["success"].all()


def test_wrong_output_shape_is_rejected(ctx):
    class Wrong(Identity):
        def generate_batch(self, x):
            return x[:, :, :8, :8]

    with pytest.raises(ValueError):
        generate_cfs(Wrong(), ctx, device="cpu")


def test_only_m0_and_clean_inputs_are_accepted(ctx):
    with pytest.raises(ValueError):
        generate_cfs(Identity(), replace(ctx, variant="m1"), device="cpu")
    with pytest.raises(NotImplementedError):
        generate_cfs(Identity(), ctx, inputs="gaussian_0.02", device="cpu")


def test_evaluate_detects_tampered_cfs(ctx):
    out = generate_cfs(Identity(), ctx, device="cpu", max_images=2)
    assert load_cfs(out)[2]["n_images"] == 2
    per_image, problems = evaluate_cfs(out, ctx, device="cpu")
    assert not problems and len(per_image) == 2
    summary = summarize(per_image)
    assert summary["validity"] == 0 and summary["n_unchanged"] == 2 and summary["mean_l1"] == 0

    np.save(out / "cfs.npy", np.full_like(np.load(out / "cfs.npy"), 2.0))
    assert any("outside [0, 1]" in problem for problem in evaluate_cfs(out, ctx, device="cpu")[1])
    with pytest.raises(FileNotFoundError):
        evaluate_cfs(cf_dir(ctx, "no_such_method"), ctx, device="cpu")


def test_load_method(tmp_path, monkeypatch):
    folder = tmp_path / "cf_methods" / "fake"
    folder.mkdir(parents=True)
    (folder / "wrapper.py").write_text(
        "from robust_gcf.cf import CFMethod\n"
        "class Fake(CFMethod):\n"
        "    name = 'fake'\n"
        "    def generate_batch(self, x):\n"
        "        return x\n"
        "def build_method():\n"
        "    return Fake()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert load_method("fake").name == "fake"
    for missing in ("dime", "no_such_method"):
        with pytest.raises(FileNotFoundError):
            load_method(missing)


def test_setup_logging_writes_the_log_file(tmp_path):
    log_file = tmp_path / "new_folder" / "generate.log"
    try:
        setup_logging(log_file)
        logging.getLogger("robust_gcf.test").info("hello")
    finally:
        for handler in logging.getLogger().handlers:
            handler.close()
        logging.getLogger().handlers.clear()
    assert "INFO robust_gcf.test: hello" in log_file.read_text(encoding="utf-8")


def test_color_formatter_colors_level_and_name():
    record = logging.LogRecord("robust_gcf.test", logging.WARNING, __file__, 1, "careful", None, None)
    line = ColorFormatter("%(message)s").format(record)
    assert "\033[33mWARNING\033[0m" in line and "\033[36mrobust_gcf.test\033[0m" in line
    assert line.endswith(": careful")
