"""E1 metrics, E2 summaries and the shared results-table update."""
import numpy as np
import pandas as pd
import pytest

from robust_gcf.evaluation.experiment_input_changes import cosine, mean_abs, rms, ssim, top_iou
from robust_gcf.evaluation.experiment_model_changes import change_kind, summarize_changes, summarize_variants
from robust_gcf.evaluation.tables import update_csv


def test_e1_metrics_on_known_change_maps():
    rng = np.random.default_rng(0)
    delta = rng.standard_normal((2, 3, 20, 20)).astype(np.float32)
    assert np.allclose(cosine(delta, delta), 1) and np.allclose(cosine(delta, -delta), -1)
    assert np.isnan(cosine(delta, np.zeros_like(delta))).all()
    assert np.allclose(top_iou(delta, delta), 1) and np.allclose(top_iou(delta, 2 * delta), 1)

    a, b = np.zeros((1, 1, 20, 20), np.float32), np.zeros((1, 1, 20, 20), np.float32)
    a[0, 0, 0] = 1  # top 5% = 20 pixels: row 0
    b[0, 0, 0, :10], b[0, 0, 1, :10] = 1, 1  # 10 of them in row 0: overlap 10, union 30
    assert top_iou(a, b)[0] == pytest.approx(10 / 30)
    assert mean_abs(a, b)[0] == pytest.approx(20 / 400) and rms(a - b)[0] == pytest.approx(np.sqrt(20 / 400))

    images = rng.random((2, 3, 32, 32)).astype(np.float32)
    assert np.allclose(ssim(images, images), 1) and (ssim(images, images[::-1]) < 0.5).all()


def test_change_kind_groups_the_instances():
    assert change_kind("seed_3") == "seed" and change_kind("seed_99") == "seed"
    assert change_kind("subsample0.8_seed1") == "subsample0.8"
    assert change_kind("weight_noise") == "weight_noise"


def test_e2_summaries_leave_out_invalid_and_flipped_factuals():
    per_image = pd.DataFrame({
        "method": "m", "inputs": "clean", "variant": ["seed_1"] * 4 + ["seed_2"] * 4,
        "change": "seed", "eval_id": [0, 1, 2, 3] * 2,
        "m0_valid": [True, True, True, False, True, True, True, True],
        "factual_positive": [True, True, False, True, True, True, True, True],
        "valid": [True, False, False, False, True, True, True, False],
        "p_cf": 0.1})
    by_variant = summarize_variants(per_image)
    first = by_variant[by_variant.variant == "seed_1"].iloc[0]
    assert (first.n_judged, first.n_factual_negative, first.validity) == (2, 1, 0.5)
    by_change = summarize_changes(by_variant).iloc[0]
    assert by_change.n_instances == 2 and by_change.validity_mean == pytest.approx((0.5 + 0.75) / 2)


def test_update_csv_replaces_only_the_rows_recomputed(tmp_path):
    path = tmp_path / "table.csv"
    update_csv(path, pd.DataFrame({"method": ["a", "b"], "value": [1, 2]}), ["method"])
    table = update_csv(path, pd.DataFrame({"method": ["b", "c"], "value": [20, 30]}), ["method"])
    assert table.to_dict("list") == {"method": ["a", "b", "c"], "value": [1, 20, 30]}


def test_reconstructions_are_used_only_with_matching_settings(tmp_path):
    import json
    from robust_gcf.cf.generate import RECONSTRUCTIONS, RECONSTRUCTIONS_INFO
    from robust_gcf.evaluation.experiment_input_changes import load_reconstructions
    assert load_reconstructions(tmp_path, [1], {"a": 1}) is None  # none stored
    np.save(tmp_path / RECONSTRUCTIONS, np.arange(3, dtype=np.float32).reshape(3, 1, 1, 1))
    (tmp_path / RECONSTRUCTIONS_INFO).write_text(json.dumps({"eval_ids": [5, 7, 9], "method_config": {"a": 1}}))
    assert load_reconstructions(tmp_path, [9, 5], {"a": 1}).flatten().tolist() == [2, 0]  # by eval_id
    assert load_reconstructions(tmp_path, [9], {"a": 2}) is None  # other settings than the CFs
    assert load_reconstructions(tmp_path, [8], {"a": 1}) is None  # image missing


def test_method_from_config_drops_settings_that_are_not_arguments():
    from robust_gcf.cf.generate import method_from_config
    method = method_from_config({"method": "revise", "method_config": {"distance_weight": 10, "resolution": 128}})
    assert method.distance_weight == 10
