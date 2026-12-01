"""End-to-end smoke tests on tiny synthetic CelebA / ChestMNIST files (no downloads)."""
import numpy as np
import pytest
import torch
from PIL import Image

from robust_gcf.core.schemas import ClassifierMeta, PreprocessSpec, TargetSpec
from robust_gcf.data.datasets import (ImageCache, build_cache, make_split_dataset,
                                     stratified_subsample, target_frame)
from robust_gcf.data.raw import get_reader
from robust_gcf.models import (FromMinusOneOne, TwoClassLogits, build_classifier,
                               load_classifier, save_classifier)
from robust_gcf.training.utils import choose_threshold

SMILING = TargetSpec(name="celeba_smiling", dataset="celeba", column="Smiling",
                     positive_name="Smiling", negative_name="Not smiling")
EFFUSION = TargetSpec(name="chestmnist_effusion", dataset="chestmnist", column="effusion",
                      positive_name="Effusion", negative_name="Healthy",
                      negative_policy="no_finding", imbalance="pos_weight")


def test_celeba_cache_and_dataset(celeba_root, tmp_path):
    cache = build_cache(get_reader("celeba", celeba_root), tmp_path / "c", 64, "center", num_workers=2)
    assert cache.images.shape == (12, 64, 64, 3)
    assert cache.manifest.splits == {"train": 8, "val": 2, "test": 2}
    # center crop == torchvision Resize(64) + CenterCrop(64)
    from torchvision import transforms as T

    ref = T.CenterCrop(64)(T.Resize(64)(Image.open(celeba_root / "img_align_celeba" / "000001.jpg").convert("RGB")))
    assert np.array_equal(np.asarray(ref), cache.images[0])

    ds = make_split_dataset(cache, SMILING, "train")
    item = ds[0]
    assert item["image"].shape == (3, 64, 64) and item["image"].dtype == torch.float32
    assert 0 <= item["image"].min() and item["image"].max() <= 1
    f = target_frame(cache, SMILING)
    assert f["label"].tolist() == cache.index["Smiling"].tolist()
    with pytest.raises(ValueError):
        target_frame(cache, EFFUSION)  # wrong dataset


def _dime_transform(size, random_flip, random_crop):
    """Verbatim from DiME's CelebADataset (normalize=True)."""
    from torchvision import transforms

    return transforms.Compose([
        transforms.Resize(size),
        transforms.RandomHorizontalFlip() if random_flip else lambda x: x,
        transforms.CenterCrop(size),
        transforms.RandomResizedCrop(size, (0.95, 1.0)) if random_crop else lambda x: x,
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])


def test_matches_dime_celeba_transform(celeba_root, tmp_path):
    from robust_gcf.data.preprocessing import dime_celeba_augmentation, to_minus_one_one

    cache = build_cache(get_reader("celeba", celeba_root), tmp_path / "c", 128, "center", num_workers=2)
    ds = make_split_dataset(cache, SMILING, "train")
    for k in range(3):
        img = Image.open(celeba_root / "img_align_celeba" / cache.index.image_id[k]).convert("RGB")
        ours = to_minus_one_one(ds[k]["image"])
        dime = _dime_transform(128, False, False)(img)
        dime_u8 = torch.round((dime * 0.5 + 0.5) * 255).to(torch.uint8).permute(1, 2, 0).numpy()
        # eval transform: identical pixels; normalized tensors equal up to float rounding
        assert np.array_equal(dime_u8, cache.images[ds.cache_indices[k]])
        assert torch.allclose(ours, dime, atol=1e-6)
        # flip before CenterCrop (DiME) == flip of the cached image (ours)
        dime_flip = _dime_transform(128, False, False)(img.transpose(Image.FLIP_LEFT_RIGHT))
        assert torch.allclose(ours.flip(-1), dime_flip, atol=1e-6)

    aug = dime_celeba_augmentation(128)
    torch.manual_seed(0)
    out = aug(ds[0]["image"])
    assert out.shape == (3, 128, 128) and 0 <= out.min() and out.max() <= 1
    # random crop keeps >= 95% of the area: output stays close to the input or its mirror
    x = ds[0]["image"]
    assert min((out - x).abs().mean(), (out - x.flip(-1)).abs().mean()) < 0.35
    assert make_split_dataset(cache, SMILING, "train", transform=aug)[0]["image"].shape == (3, 128, 128)


def test_chest_no_finding_policy(chest_root, tmp_path):
    src = get_reader("chestmnist", chest_root, size=64)
    cache = build_cache(src, tmp_path / "c", 64, "none", num_workers=2)
    assert cache.images.shape == (32, 64, 64, 1)
    f = target_frame(ImageCache(tmp_path / "c"), EFFUSION)
    tr = f[f.split == "train"]
    assert len(tr) == 20 - 7 and tr.label.sum() == 7  # atelectasis-only rows dropped
    ds = make_split_dataset(cache, EFFUSION, "train", subsample=0.5, seed=3)
    assert len(ds) == 4 + 3  # round(.5*7)=4 (python banker's rounding: 3.5 -> 4), round(.5*6)=3


def test_stratified_subsample_deterministic():
    y = np.array([0] * 80 + [1] * 20)
    a, b = stratified_subsample(y, 0.5, 7), stratified_subsample(y, 0.5, 7)
    assert np.array_equal(a, b) and y[a].sum() == 10 and len(a) == 50


@pytest.mark.parametrize("channels", [1, 3])
def test_classifier_roundtrip_and_gradients(channels, tmp_path):
    target = EFFUSION if channels == 1 else SMILING
    pre = PreprocessSpec.default_for(channels)
    model = build_classifier("densenet121", pre, pretrained=False, threshold=0.3).eval()
    meta = ClassifierMeta(target=target, preprocess=pre, threshold=0.3, seed=0)
    save_classifier(model, meta, tmp_path / "m0")
    loaded = load_classifier(tmp_path / "m0")
    assert loaded.meta.target == target and loaded.threshold == 0.3

    x = torch.rand(2, channels, 128, 128)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=1e-6)
    assert loaded(x).shape == (2,)

    # white-box access: gradients w.r.t. the input, none w.r.t. frozen weights
    x256 = torch.rand(2, channels, 256, 256, requires_grad=True)  # e.g. GCD resolution
    loaded(x256).sum().backward()
    assert x256.grad is not None and x256.grad.abs().sum() > 0
    assert all(p.grad is None for p in loaded.parameters())

    # adapters
    with torch.no_grad():
        p = torch.sigmoid(loaded(x))
        assert torch.allclose(torch.softmax(TwoClassLogits(loaded)(x), 1)[:, 1], p, atol=1e-6)
        assert torch.allclose(FromMinusOneOne(loaded)(x * 2 - 1), loaded(x), atol=1e-5)

    with pytest.raises(ValueError):
        loaded(torch.rand(1, 4 - channels if channels == 3 else 3, 128, 128))


def test_threshold():
    p = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.1])
    y = np.array([1, 1, 0, 1, 0, 0])
    assert choose_threshold(p, y, "fixed") == 0.5
    assert choose_threshold(p, y, "youden") in (0.8, 0.4)
    t = choose_threshold(p, y, "f1")
    assert ((p >= t) == y.astype(bool)).sum() >= 4


def test_core_has_no_torch_import():
    import subprocess
    import sys

    code = ("import sys, robust_gcf.core, robust_gcf.core.paths; "
            "bad=[m for m in ('torch','lightning','pytorch_lightning','numpy') if m in sys.modules]; "
            "assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_readers_implement_base_class(celeba_root, chest_root):
    from robust_gcf.data.raw import CelebAReader, ChestMNISTReader, READERS, RawDatasetReader

    assert set(READERS) == {"celeba", "chestmnist"}
    for reader in (get_reader("celeba", celeba_root), get_reader("chestmnist", chest_root, size=64)):
        assert isinstance(reader, RawDatasetReader)
        meta = reader.metadata()
        assert list(meta.columns[:2]) == ["image_id", "split"]
        assert list(meta.columns[2:]) == list(reader.label_columns)
        assert len(reader) == len(meta)
        assert len(reader.load(0).getbands()) == reader.channels
    with pytest.raises(ValueError):
        get_reader("mnist", celeba_root)

    class Incomplete(RawDatasetReader):  # abstract methods missing -> cannot instantiate
        name, channels = "x", 1

    with pytest.raises(TypeError):
        Incomplete()
    assert issubclass(CelebAReader, RawDatasetReader) and issubclass(ChestMNISTReader, RawDatasetReader)
