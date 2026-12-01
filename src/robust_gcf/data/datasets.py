"""Torch Datasets over the image cache, per task. NO Lightning import: usable from any CF-method env.

    ds = make_split_dataset(cache, target, "train", transform)     # one task, one split
    loader = DataLoader(ds, batch_size=64, sampler=balanced_sampler(ds.labels, seed))

Item format (dict, so method adapters can add keys, e.g. COIN's dummy 'masks'):
    {"image": float32 (C, R, R) in [0, 1], "label": float32 scalar (1 = positive), "index": int}
Without labels (generative models trained per dataset), items have no "label".
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd
from pathlib import Path
import shutil

import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from robust_gcf.core.paths import DEFAULT_CROP, cache_dir
from robust_gcf.core.schemas import TargetSpec, CacheManifest
from robust_gcf.data.raw import get_reader
from robust_gcf.data.preprocessing import to_float_chw, crop_and_resize, to_uint8_hwc
from robust_gcf.data.targets import binary_labels
from concurrent.futures import ThreadPoolExecutor


IMAGES, INDEX, MANIFEST = "images.npy", "index.parquet", "manifest.json"


def as_cache(cache) -> ImageCache:
    """An `ImageCache`, opening it if `cache` is a path."""
    return cache if isinstance(cache, ImageCache) else ImageCache(cache)


class ImageCache:
    """uint8 image cache: one .npy memmap (N, H, W, C) + index.parquet + manifest.json.

    Layout: {data_root}/cache/{dataset}/{crop}_{resolution}/
    images.npy      uint8, (N, R, R, C), memory-mapped read-only
    index.parquet   cache_index, image_id, split, <label columns as int8 0/1>
    manifest.json   CacheManifest; written last (a cache without it is incomplete)
    """
    def __init__(self, path):
        self.path = Path(path)
        if not (self.path / MANIFEST).exists():
            raise FileNotFoundError(f"no complete cache at {self.path} (missing {MANIFEST})")
        self.manifest = CacheManifest.load(self.path / MANIFEST)
        self._images: np.ndarray | None = None
        self._index: pd.DataFrame | None = None

    @property
    def images(self) -> np.ndarray:
        if self._images is None:
            self._images = np.load(self.path / IMAGES, mmap_mode="r")
        return self._images

    @property
    def index(self) -> pd.DataFrame:
        if self._index is None:
            self._index = pd.read_parquet(self.path / INDEX)
        return self._index

    def __len__(self) -> int:
        return self.manifest.num_images

    def __getitem__(self, i: int) -> np.ndarray:
        return self.images[i]

    # Keep pickles small and memmap-free; each DataLoader worker reopens lazily.
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_images"] = None
        state["_index"] = None
        return state


def _write_images(reader, path: Path, n: int, resolution: int, crop: str, num_workers: int) -> None:
    arr = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.uint8, shape=(n, resolution, resolution, reader.channels)
    )

    def work(i: int) -> None:
        a = to_uint8_hwc(crop_and_resize(reader.load(i), resolution, crop))
        if a.shape[-1] != reader.channels:
            raise ValueError(f"image {i}: expected {reader.channels} channels, got {a.shape[-1]}")
        arr[i] = a

    step = max(n // 20, 1000)
    with ThreadPoolExecutor(max_workers=max(num_workers, 1)) as ex:
        for k, _ in enumerate(ex.map(work, range(n)), 1):
            if k % step == 0 or k == n:
                print(f"[cache] {reader.name}: {k}/{n}", flush=True)
    arr.flush()
    del arr  # release the mapping before the directory is renamed (Windows)


def build_cache(reader, out_dir, resolution: int, crop: str = "center",
                num_workers: int = 8, overwrite: bool = False) -> ImageCache:
    """Preprocess every image of `reader` once and store it as a uint8 cache; return it opened.

    Each raw image is loaded, cropped and resized to `resolution` x `resolution` with
    `crop_and_resize(..., crop)`, then written to `images.npy` (N, R, R, C), in the row order
    of `reader.metadata()`. That row position becomes `cache_index`, the permanent image id
    used by datasets, eval sets and CF outputs. `index.parquet` stores the metadata (image_id,
    split, all label columns) with `cache_index` as first column; `manifest.json` records how
    the cache was built.

    Args:
        reader: a `RawDatasetReader` (see `robust_gcf.data.raw`) providing `name`, `channels`,
            `label_columns`, `description`, `metadata()` and `load(i) -> PIL.Image`.
        out_dir: final cache folder, usually `core.paths.cache_dir(data_root, dataset, res, crop)`.
        resolution: side length of the stored square images (128 for classifiers; 256 for GCD).
        crop: "center" (resize shorter side + center crop; equals DiME's CelebA transform) or
            "none" (square inputs, resize only). See `preprocessing.crop_and_resize`.
        num_workers: threads decoding/resizing images in parallel.
        overwrite: rebuild even if a complete cache already exists.

    Behaviour:
        * Idempotent: if `out_dir/manifest.json` exists and `overwrite` is False, the existing
          cache is returned without touching the raw data.
        * Atomic: everything is written to `<out_dir>.tmp` and renamed to `out_dir` only after
          the manifest (written last) is saved. A crashed build leaves no manifest, so
          `ImageCache` refuses to open it, and the next call starts over.

    Raises:
        ValueError: an image has a different channel count than `reader.channels`, or a
            crop policy is unknown / not applicable (e.g. "none" on non-square images).
    """
    out_dir = Path(out_dir)
    if (out_dir / MANIFEST).exists() and not overwrite:
        return ImageCache(out_dir)
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    meta = reader.metadata().reset_index(drop=True)
    n = len(meta)
    _write_images(reader, tmp / IMAGES, n, resolution, crop, num_workers)

    index = meta.copy()
    index.insert(0, "cache_index", np.arange(n, dtype=np.int64))
    index.to_parquet(tmp / INDEX, index=False)

    CacheManifest(
        dataset=reader.name,
        resolution=resolution,
        channels=reader.channels,
        crop=crop,
        num_images=n,
        splits={str(k): int(v) for k, v in index["split"].value_counts().items()},
        label_columns=list(reader.label_columns),
        source=reader.description,
    ).save(tmp / MANIFEST)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return ImageCache(out_dir)


class CachedImageDataset(Dataset):
    def __init__(self, cache: Union[ImageCache, str], cache_indices: Sequence[int],
                 labels: Optional[Sequence[int]] = None, transform: Optional[Callable] = None):
        self.cache = as_cache(cache)
        self.cache_indices = np.asarray(cache_indices, dtype=np.int64)
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)
        if self.labels is not None and len(self.labels) != len(self.cache_indices):
            raise ValueError("labels and cache_indices differ in length")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.cache_indices)

    def __getitem__(self, i: int) -> dict:
        ci = int(self.cache_indices[i])
        x = to_float_chw(self.cache[ci])
        if self.transform is not None:
            x = self.transform(x)
        item = {"image": x, "index": ci}
        if self.labels is not None:
            item["label"] = torch.tensor(float(self.labels[i]))
        return item


def target_frame(cache, target: TargetSpec) -> pd.DataFrame:
    cache = as_cache(cache)
    if cache.manifest.dataset != target.dataset:
        raise ValueError(f"target {target.name} is for {target.dataset}, cache is {cache.manifest.dataset}")
    return binary_labels(cache.index, target, cache.manifest.label_columns)


def balanced_sampler(labels: Sequence[int], seed: int = 0,
                     num_samples: Optional[int] = None) -> WeightedRandomSampler:
    """Seeded class-balanced sampler: each class is drawn with equal probability.

    Weights are 1 / class count, drawn with replacement; one "epoch" is `num_samples`
    draws (default: len(labels)). Plain torch, so Lightning and non-Lightning training
    loops (COIN, HAVE, REVISE) get identical balancing for the same seed. Use it as
    `DataLoader(ds, batch_size=..., sampler=balanced_sampler(ds.labels, seed))`.
    """
    y = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(y, minlength=2)
    if len(counts) != 2 or (counts == 0).any():
        raise ValueError(f"balanced_sampler needs both classes, got counts {counts.tolist()}")
    w = 1.0 / counts[y]
    g = torch.Generator().manual_seed(int(seed))
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                 len(y) if num_samples is None else int(num_samples),
                                 replacement=True, generator=g)


def stratified_subsample(labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Positions of a class-stratified random subsample (seeded; for E2 retraining)."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(labels):
        pos = np.flatnonzero(labels == c)
        k = max(1, int(round(fraction * len(pos))))
        keep.append(rng.choice(pos, size=k, replace=False))
    return np.sort(np.concatenate(keep))


def make_split_dataset(cache, target: TargetSpec, split: str, transform=None,
                       subsample: Optional[float] = None, seed: int = 0) -> CachedImageDataset:
    cache = as_cache(cache)
    f = target_frame(cache, target)
    f = f[f["split"] == split]
    idx, lab = f["cache_index"].to_numpy(), f["label"].to_numpy()
    if subsample is not None and subsample < 1:
        sel = stratified_subsample(lab, subsample, seed)
        idx, lab = idx[sel], lab[sel]
    return CachedImageDataset(cache, idx, lab, transform)



def load_dataset(dataset: str, raw_root, data_root="data", resolution: int = 128,
                 crop: Optional[str] = None, download: bool = False,
                 num_workers: int = 8, overwrite: bool = False) -> ImageCache:
    """Open the cache for `dataset`, building it from the raw files on first use."""
    crop = crop or DEFAULT_CROP[dataset]
    path = cache_dir(data_root, dataset, resolution, crop)
    if (path / MANIFEST).exists() and not overwrite:
        return ImageCache(path)
    kwargs = {"size": resolution, "download_if_missing": download} if dataset == "chestmnist" else {}
    reader = get_reader(dataset, raw_root, **kwargs)
    return build_cache(reader, path, resolution, crop, num_workers=num_workers, overwrite=overwrite)
