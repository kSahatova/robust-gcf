import json

import matplotlib
import pytest

matplotlib.use("Agg")

from robust_gcf.data import explore
from robust_gcf.data.datasets import load_dataset
from robust_gcf.data.targets import load_target  # noqa: E402


@pytest.mark.parametrize("name,raw,res", [("celeba_smiling", "celeba_root", 128),
                                          ("chestmnist_effusion", "chest_root", 64)])
def test_explore_end_to_end(name, raw, res, request, tmp_path):
    raw_root = request.getfixturevalue(raw)
    target = load_target(name)
    cache = load_dataset(target.dataset, raw_root, tmp_path / "data", resolution=res, num_workers=2)
    assert load_dataset(target.dataset, raw_root, tmp_path / "data", resolution=res).path == cache.path

    ex = explore.sample_examples(cache, target, n_per_class=2)
    assert set(ex) == {0, 1} and all(len(v) == 2 for v in ex.values())
    labels = cache.index.set_index("cache_index")[target.column]
    assert (labels.loc[ex[1]] == 1).all() and (labels.loc[ex[0]] == 0).all()

    fig = explore.show_examples(cache, target, n_per_class=3)
    rows = 4 if target.dataset == "celeba" else 2  # DiME rows by default only for CelebA
    assert len(fig.axes) == rows * 3
    assert len(explore.show_examples(cache, target, n_per_class=3, dime_transform=True).axes) == 4 * 3
    assert len(explore.show_examples(cache, target, n_per_class=3, dime_transform=False).axes) == 2 * 3

    s = explore.compute_stats(cache, target, batch_size=4)
    tr = s["splits"]["train"]
    assert tr["n"] == tr["n_pos"] + tr["n_neg"]
    assert s["training"]["pos_weight"] == pytest.approx(tr["n_neg"] / tr["n_pos"], abs=1e-4)
    assert len(s["pixels_train"]["mean"]) == cache.manifest.channels
    json.dumps(s)  # serializable
    assert target.name in explore.format_stats(s)

    if target.dataset == "chestmnist":
        assert tr["excluded"] == 7  # atelectasis-only rows under "no_finding"
        mean = cache.images[cache.index.split.eq("train").to_numpy()].mean() / 255
        assert s["pixels_train"]["mean"][0] == pytest.approx(mean, abs=1e-3)


def test_cli(celeba_root, tmp_path):
    out = tmp_path / "out"
    explore.main(["--target", "celeba_smiling", "--raw-root", str(celeba_root),
                  "--data-root", str(tmp_path / "data"), "--out", str(out), "--n-per-class", "2",
                  "--num-workers", "2"])
    assert (out / "examples.png").stat().st_size > 0
    assert json.loads((out / "stats.json").read_text())["target"] == "celeba_smiling"
    explore.main(["--target", "celeba_smiling", "--raw-root", str(celeba_root),
                  "--data-root", str(tmp_path / "data"), "--out", str(out / "no_dime"),
                  "--n-per-class", "2", "--no-dime_transform"])
    assert (out / "no_dime" / "examples.png").stat().st_size > 0
