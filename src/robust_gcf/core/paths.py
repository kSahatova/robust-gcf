"""Canonical on-disk layout (stdlib only)."""
from pathlib import Path
from typing import Union

PathLike = Union[str, Path]

# Cache crop per dataset when none is given: CelebA center-cropped (= DiME's eval transform),
# ChestMNIST already square.
DEFAULT_CROP = {"celeba": "center", "chestmnist": "none"}


def cache_dir(data_root: PathLike, dataset: str, resolution: int, crop: str) -> Path:
    return Path(data_root) / "cache" / dataset / "{}_{}".format(crop, resolution)


def classifier_dir(outputs_root: PathLike, dataset: str, target: str, variant: str) -> Path:
    return Path(outputs_root) / "classifiers" / dataset / target / variant


def evalset_dir(outputs_root: PathLike, dataset: str, target: str) -> Path:
    return Path(outputs_root) / "evalsets" / dataset / target


def cfs_dir(outputs_root: PathLike, dataset: str, target: str, inputs: str, method: str) -> Path:
    """CFs of `method` for the input set `inputs` ("clean" or a perturbed copy), made with M0."""
    return Path(outputs_root) / "cfs" / dataset / target / inputs / method


def metrics_dir(outputs_root: PathLike, dataset: str, target: str) -> Path:
    return Path(outputs_root) / "metrics" / dataset / target


def autoencoder_dir(outputs_root: PathLike, dataset: str, name: str) -> Path:
    return Path(outputs_root) / "autoencoders" / dataset / name
