"""Raw-dataset readers: the original files, read once when a cache is built (`data.datasets`).

`RawDatasetReader` subclasses (`CelebAReader`, `ChestMNISTReader`) give one uniform view:
    metadata()  one row per image: [image_id, split, *label_columns]
                split in {"train", "val", "test"}; label columns are int8 0/1
    load(i)     raw image of row i as a PIL image (mode "RGB" or "L")
Readers do no resizing or cropping; that happens once, in `cache.build_cache`.
To add a dataset: subclass `RawDatasetReader` and register it in `READERS`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from PIL import Image


class RawDatasetReader(ABC):
    """Interface of a raw-dataset reader (see module docstring)."""

    #: dataset name, matches `TargetSpec.dataset` and the cache path
    name: str
    #: channels of the images returned by `load` (3 = RGB, 1 = grayscale)
    channels: int

    @property
    @abstractmethod
    def label_columns(self) -> List[str]:
        """Names of the 0/1 label columns in `metadata()`."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable provenance, stored in the cache manifest."""

    @abstractmethod
    def metadata(self) -> pd.DataFrame:
        """One row per image: image_id, split, then `label_columns`."""

    @abstractmethod
    def load(self, i: int) -> Image.Image:
        """Raw image of metadata row `i`."""

    def __len__(self) -> int:
        return len(self.metadata())


# ------------------------------------------------------------------------------ CelebA

CELEBA_SPLITS = {0: "train", 1: "val", 2: "test"}


def _celeba_root(root: Path) -> Path:
    for cand in (root, root / "celeba"):
        if any((cand / f).exists() for f in ("list_attr_celeba.txt", "list_attr_celeba.csv")):
            return cand
    raise FileNotFoundError(f"CelebA attribute file not found under {root}")


def _celeba_attributes(root: Path) -> pd.DataFrame:
    txt = root / "list_attr_celeba.txt"
    if txt.exists():
        lines = txt.read_text().splitlines()
        names = lines[1].split()
        rows = [ln.split() for ln in lines[2:] if ln.strip()]
        ids = [r[0] for r in rows]
        vals = np.asarray([r[1:] for r in rows], dtype=np.int8)
        df = pd.DataFrame(vals, columns=names)
        df.insert(0, "image_id", ids)
    else:
        df = pd.read_csv(root / "list_attr_celeba.csv")
        names = [c for c in df.columns if c != "image_id"]
        df[names] = df[names].astype(np.int8)
    df[names] = (df[names] > 0).astype(np.int8)  # {-1, 1} -> {0, 1}
    return df


def _celeba_partition(root: Path) -> pd.DataFrame:
    txt = root / "list_eval_partition.txt"
    if txt.exists():
        return pd.read_csv(txt, sep=r"\s+", header=None, names=["image_id", "partition"])
    return pd.read_csv(root / "list_eval_partition.csv")


class CelebAReader(RawDatasetReader):
    """CelebA (aligned & cropped JPEGs, 178x218) from local files.

    Expected under `root` (or `root/celeba`), e.g. root = data/raw/celeba:
      img_align_celeba/*.jpg   (flat; un-nest Kaggle's img_align_celeba/img_align_celeba/)
      attributes + partition as official .txt (list_attr_celeba.txt, list_eval_partition.txt)
      or Kaggle .csv (list_attr_celeba.csv, list_eval_partition.csv)
    """

    name = "celeba"
    channels = 3

    def __init__(self, root):
        self.root = _celeba_root(Path(root))
        self.image_dir = self.root / "img_align_celeba"
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"image folder not found: {self.image_dir}")
        self._meta: pd.DataFrame | None = None

    @property
    def description(self) -> str:
        return f"CelebA aligned ({self.root})"

    def metadata(self) -> pd.DataFrame:
        if self._meta is None:
            attrs = _celeba_attributes(self.root)
            part = _celeba_partition(self.root)
            df = attrs.merge(part, on="image_id", how="inner", validate="one_to_one")
            if len(df) != len(attrs):
                raise ValueError("attribute and partition files disagree on image ids")
            df.insert(1, "split", df.pop("partition").map(CELEBA_SPLITS))
            self._meta = df.sort_values("image_id").reset_index(drop=True)
        return self._meta

    @property
    def label_columns(self) -> List[str]:
        return [c for c in self.metadata().columns if c not in ("image_id", "split")]

    def load(self, i: int) -> Image.Image:
        image_id = self.metadata().at[i, "image_id"]
        with Image.open(self.image_dir / image_id) as im:
            return im.convert("RGB")


# -------------------------------------------------------------------------- ChestMNIST

# Label order of MedMNIST's `chestmnist` (INFO["chestmnist"]["label"]).
CHESTMNIST_LABELS = [
    "atelectasis", "cardiomegaly", "effusion", "infiltration", "mass", "nodule", "pneumonia",
    "pneumothorax", "consolidation", "edema", "emphysema", "fibrosis", "pleural", "hernia",
]
CHESTMNIST_SPLITS = ("train", "val", "test")


def chestmnist_npz_path(root, size: int) -> Path:
    return Path(root) / ("chestmnist.npz" if size == 28 else f"chestmnist_{size}.npz")


def download_chestmnist(root, size: int = 128) -> Path:
    import medmnist  # optional dependency

    Path(root).mkdir(parents=True, exist_ok=True)
    medmnist.ChestMNIST(split="train", download=True, size=size, root=str(root))
    return chestmnist_npz_path(root, size)


class ChestMNISTReader(RawDatasetReader):
    """ChestMNIST+ (NIH ChestX-ray14 via MedMNIST+) from the MedMNIST .npz file.

    Uses the official MedMNIST train/val/test splits. Image ids are "<split>_<position>" because
    MedMNIST does not ship the original NIH file names.
    """

    name = "chestmnist"
    channels = 1
    label_columns = list(CHESTMNIST_LABELS)

    def __init__(self, root, size: int = 128, download_if_missing: bool = False):
        self.size = size
        self.path = chestmnist_npz_path(root, size)
        if not self.path.exists():
            if not download_if_missing:
                raise FileNotFoundError(f"{self.path} not found (pass download_if_missing=True)")
            download_chestmnist(root, size)
        self._images: np.ndarray | None = None
        self._meta: pd.DataFrame | None = None

    @property
    def description(self) -> str:
        return f"MedMNIST+ chestmnist size={self.size} ({self.path.name})"

    def _load(self) -> None:
        with np.load(self.path) as z:
            imgs, frames = [], []
            for split in CHESTMNIST_SPLITS:
                x, y = z[f"{split}_images"], z[f"{split}_labels"]
                if y.shape[1] != len(CHESTMNIST_LABELS):
                    raise ValueError(f"expected {len(CHESTMNIST_LABELS)} labels, got {y.shape[1]}")
                imgs.append(x)
                f = pd.DataFrame(y.astype(np.int8), columns=CHESTMNIST_LABELS)
                f.insert(0, "split", split)
                f.insert(0, "image_id", [f"{split}_{i}" for i in range(len(f))])
                frames.append(f)
        self._images = np.concatenate(imgs)
        self._meta = pd.concat(frames, ignore_index=True)

    def metadata(self) -> pd.DataFrame:
        if self._meta is None:
            self._load()
        return self._meta

    def load(self, i: int) -> Image.Image:
        if self._images is None:
            self._load()
        a = self._images[i]
        if a.ndim == 3:  # defensive: (H, W, 1)
            a = a[..., 0]
        return Image.fromarray(np.ascontiguousarray(a, dtype=np.uint8))  # 2-D uint8 -> mode "L"


READERS = {r.name: r for r in (CelebAReader, ChestMNISTReader)}


def get_reader(name: str, root, **kwargs) -> RawDatasetReader:
    """Reader for dataset `name` ("celeba", "chestmnist") over the raw files in `root`."""
    if name not in READERS:
        raise ValueError(f"unknown dataset {name!r}; available: {sorted(READERS)}")
    return READERS[name](root, **kwargs)
