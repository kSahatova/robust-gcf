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
from robust_gcf.data.evalset import build_evalset, load_evalset, reduce_evalset
from robust_gcf.data.perturbations import (PerturbedSet, add_gaussian_noise, build_perturbed_sets,
                                           centered_classifier, choose_sigma_max, passes_filter,
                                           predict_proba, sweep_sigma)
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
        return x, [{"noise": 0.0} for _ in x]


class Noisy(CFMethod):
    """Stochastic: adds noise from torch's global generator and records its first draw."""
    name = "noisy"
    stochastic = True

    def generate_batch(self, x):
        self._batch_sizes = getattr(self, "_batch_sizes", []) + [len(x)]
        noise = torch.rand_like(x)
        return (x + 0.1 * noise).clamp(0, 1), [{"draw": noise.flatten()[0].item()} for _ in x]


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


def test_method_conventions(ctx):
    method = SmallMinusOneOne()
    out = generate_cfs(method, ctx, seed=1, batch_size=2, device="cpu")
    assert method._input_shape == (2, 3, 32, 32) and method._input_min < 0  # deterministic: batched
    assert method._logits_shape == (2, 2)
    cfs = np.load(out / "cfs.npy")
    assert cfs.shape == (N_IMAGES, 3, RESOLUTION, RESOLUTION) and cfs.min() >= 0 and cfs.max() <= 1
    assert "deterministic" in json.loads((out / "config.json").read_text())["seeding"]


def test_stochastic_methods_are_seeded_per_image(ctx):
    def draws(**kwargs):
        method = Noisy()
        out = generate_cfs(method, ctx, device="cpu", overwrite=True, **kwargs)
        meta = pd.read_parquet(out / "meta.parquet")
        return method, dict(zip(meta["eval_id"], meta["extras"].map(lambda e: json.loads(e)["draw"])))

    method, reference = draws(seed=0, batch_size=3)
    assert set(method._batch_sizes) == {1}  # one image at a time
    assert len(set(reference.values())) == N_IMAGES  # images get different draws
    assert draws(seed=0, batch_size=1)[1] == reference  # batch size does not matter
    assert draws(seed=1, batch_size=3)[1] != reference  # the run seed does

    out = build_perturbed_sets(ctx, [0.01], n_images=None, device="cpu")[0]
    perturbed = draws(seed=0, inputs="gaussian_0.01")[1]  # same draws as the clean run
    assert perturbed == {i: reference[i] for i in PerturbedSet(out).eval_ids}


def test_success_means_p_cf_below_the_threshold(ctx):
    out = generate_cfs(Identity(), replace(ctx, threshold=0.999), device="cpu")
    assert pd.read_parquet(out / "meta.parquet")["success"].all()


def test_wrong_output_shape_is_rejected(ctx):
    class Wrong(Identity):
        def generate_batch(self, x):
            return x[:, :, :8, :8]

    with pytest.raises(ValueError):
        generate_cfs(Wrong(), ctx, device="cpu")


def test_only_m0_and_existing_inputs_are_accepted(ctx):
    with pytest.raises(ValueError):
        generate_cfs(Identity(), replace(ctx, variant="m1"), device="cpu")
    with pytest.raises(FileNotFoundError):
        generate_cfs(Identity(), ctx, inputs="gaussian_0.02", device="cpu")


def test_reduce_evalset_keeps_a_subset(ctx):
    full = load_evalset(ctx)
    reduce_evalset(ctx, 2)
    reduced = load_evalset(ctx)
    assert len(reduced) == 2 and reduced.spec.reduced_from == N_IMAGES
    assert set(reduced.eval_ids) < set(full.eval_ids)
    position = list(full.eval_ids).index(reduced.eval_ids[0])
    assert np.array_equal(reduced.images[0], full.images[position])
    assert len(load_evalset(outputs_root=reduced.path.parent.parent.parent, dataset="celeba",
                            target=f"{SMILING.name}/full_n{N_IMAGES}")) == N_IMAGES
    with pytest.raises(ValueError):
        reduce_evalset(ctx, 1)  # once only


def test_noise_is_seeded_per_image_and_shared_across_sigmas():
    x = np.full((3, 1, 4, 4), 0.5, dtype=np.float32)
    small, large = add_gaussian_noise(x, [0, 1, 2], 0.01, seed=0), add_gaussian_noise(x, [0, 1, 2], 0.03, seed=0)
    assert np.allclose((large - x), 3 * (small - x), atol=1e-6)  # same z, three times the size
    assert np.array_equal(add_gaussian_noise(x[1:], [1, 2], 0.01, seed=0), small[1:])  # batch-independent
    assert not np.array_equal(add_gaussian_noise(x, [0, 1, 2], 0.01, seed=1), small)
    assert add_gaussian_noise(x, [0, 1, 2], 10.0, seed=0).min() == 0.0  # clipped to [0, 1]


def test_filter_and_sigma_max():
    p_clean = np.array([0.9, 0.9, 0.9, 0.52])
    p_perturbed = np.array([0.88, 0.96, 0.86, 0.48])  # ok, |dp| too large, ok, prediction flipped
    assert passes_filter(p_clean, p_perturbed).tolist() == [True, False, True, False]
    sweep = pd.DataFrame({"sigma": [0.005, 0.01, 0.02, 0.03], "pass_rate": [1.0, 0.95, 0.85, 0.92]})
    assert choose_sigma_max(sweep) == 0.01  # stops at the first level below 90%
    assert choose_sigma_max(sweep.assign(pass_rate=0.5)) is None


def test_cfs_from_a_perturbed_copy(ctx):
    sweep = sweep_sigma(ctx, sigmas=[0.01, 0.5], n_draws=2, device="cpu")
    assert sweep["n_pass"].tolist()[0] == 2 * N_IMAGES  # untrained M0: rejection is tested in test_filter...
    assert (sweep["max_abs_dp"].diff().dropna() > 0).all()  # larger sigma, larger change
    out, out_large = build_perturbed_sets(ctx, [0.01, 0.5], n_images=None, device="cpu")
    copy, copy_large = PerturbedSet(out), PerturbedSet(out_large)
    assert np.array_equal(copy.eval_ids, copy_large.eval_ids)  # same images at every level
    assert copy.spec.n_kept <= min(copy.spec.n_pass_level, copy_large.spec.n_pass_level)
    # filter on the centered probability: threshold 0.01 -> 0.5, same as ThresholdCentered(M0)
    centered = centered_classifier(ctx, "cpu")
    clean_p = predict_proba(centered, load_evalset(ctx).tensor().numpy())
    assert np.allclose(copy.items["p_centered"], clean_p[np.isin(load_evalset(ctx).eval_ids, copy.eval_ids)])
    assert np.allclose(copy.items["p_centered_perturbed"], predict_proba(centered, copy.images))
    assert copy.spec.probability == "centered"
    assert out.name == "gaussian_0.01" and len(copy) == copy.spec.n_kept == N_IMAGES
    clean = load_evalset(ctx).tensor().numpy()
    assert 0 < np.abs(copy.images - clean).max() and np.abs(copy.images - clean).std() < 0.02

    cfs_folder = generate_cfs(Identity(), ctx, inputs="gaussian_0.01", device="cpu")
    assert cfs_folder.parent.name == "gaussian_0.01"
    assert np.array_equal(np.load(cfs_folder / "cfs.npy"), copy.images)
    per_image, problems = evaluate_cfs(cfs_folder, ctx, device="cpu")
    assert not problems and (per_image["inputs"] == "gaussian_0.01").all() and (per_image["l1"] == 0).all()

    method = SmallMinusOneOne()  # another resolution: the perturbed image is resized
    generate_cfs(method, ctx, inputs="gaussian_0.01", device="cpu")
    assert method._input_shape[-1] == 32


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
    with pytest.raises(FileNotFoundError):
        load_method("no_such_method")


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


def test_e1_subset_and_clean_cfs_on_the_same_images(ctx):
    with pytest.raises(ValueError):
        build_perturbed_sets(ctx, [0.01], n_images=N_IMAGES + 1, device="cpu")
    small, large = (PerturbedSet(out) for out in build_perturbed_sets(ctx, [0.01, 0.02], n_images=2, device="cpu"))
    assert len(small) == small.spec.n_kept == 2 and small.spec.n_pass_all == N_IMAGES
    assert np.array_equal(small.eval_ids, large.eval_ids)

    out = generate_cfs(Identity(), ctx, device="cpu", same_images_as="gaussian_0.01")
    meta = pd.read_parquet(out / "meta.parquet")
    assert meta["eval_id"].tolist() == small.eval_ids.tolist()
    assert json.loads((out / "config.json").read_text())["same_images_as"] == "gaussian_0.01"
    per_image, problems = evaluate_cfs(out, ctx, device="cpu")
    assert not problems and (per_image["l1"] == 0).all()  # factuals matched by eval_id
