"""Geometric preprocessing (applied once, when building the cache) and train augmentation.

Classifier-side resize/normalize is NOT here: it lives inside `ClassifierWrapper`, so every
CF method feeds the classifier the same [0,1] images and gets identical preprocessing.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

CROP_POLICIES = ("center", "none")


def crop_and_resize(img: Image.Image, size: int, policy: str = "center") -> Image.Image:
    """Produce a `size` x `size` image.

    "center": torchvision `Resize(size)` (shorter side, bilinear, PIL antialiasing) +
              `CenterCrop(size)`: the deterministic part of DiME's `CelebADataset` transform
              (its eval-time transform before Normalize). Tested against DiME's code.
    "none":   input must already be square; resize only if needed.
    """
    from torchvision.transforms import functional as F

    if policy == "center":
        return F.center_crop(F.resize(img, size), size)
    if policy == "none":
        w, h = img.size
        if w != h:
            raise ValueError(f"crop policy 'none' requires square images, got {w}x{h}")
        return img if w == size else F.resize(img, [size, size])
    raise ValueError(f"unknown crop policy {policy!r}; expected one of {CROP_POLICIES}")


def to_uint8_hwc(img: Image.Image) -> np.ndarray:
    a = np.asarray(img, dtype=np.uint8)
    return a[..., None] if a.ndim == 2 else a


def to_float_chw(a: np.ndarray):
    """uint8 HWC (possibly a read-only memmap view) -> float32 CHW tensor in [0, 1]."""
    import torch

    x = np.array(a.transpose(2, 0, 1), dtype=np.float32)  # always a writable copy
    x *= 1.0 / 255.0
    return torch.from_numpy(x)


def to_minus_one_one(x):
    """[0, 1] -> [-1, 1]: DiME's `Normalize([0.5]*3, [0.5]*3)`, for feeding DiME/GCD code."""
    return x * 2.0 - 1.0


def from_minus_one_one(x):
    """[-1, 1] -> [0, 1], the inverse of `to_minus_one_one`."""
    return (x + 1.0) * 0.5


def dime_celeba_augmentation(size: int, random_flip: bool = True, random_crop: bool = True,
                             crop_scale=(0.95, 1.0)):
    """Random part of DiME's CelebADataset transform, applied to the cached (center-cropped) image.

    DiME: Resize -> RandomHorizontalFlip -> CenterCrop -> RandomResizedCrop(scale=(0.95, 1)).
    Flipping before the center crop equals flipping after it for CelebA: 178x218 resizes to
    128x156, so the crop is purely vertical. Resize + CenterCrop is baked into the cache.
    Differences: the crop here works on a uint8-derived tensor, not on a PIL image, so the
    resampling can differ by up to about one gray level.

    size: output side length = the cache resolution (DiME: `RandomResizedCrop(image_size, ...)`).
    torchvision transforms act on CHW tensors and are picklable (spawned DataLoader workers).
    """
    from torchvision.transforms import RandomHorizontalFlip, RandomResizedCrop, Compose

    ts = []
    if random_flip:
        ts.append(RandomHorizontalFlip())
    if random_crop:
        try:
            ts.append(RandomResizedCrop(size, scale=tuple(crop_scale), antialias=True))
        except TypeError:  # torchvision < 0.13 has no `antialias` (crops only upsample here)
            ts.append(RandomResizedCrop(size, scale=tuple(crop_scale)))
    return Compose(ts) if ts else None


def train_transform(dataset: str, size: int, augment=None):
    """Training augmentation for images of side `size`. None/True -> dataset default, False -> none.

    CelebA: DiME's augmentation (flip + RandomResizedCrop(scale=(0.95, 1))).
    ChestMNIST: none.
    """
    if augment is False:
        return None
    if dataset == "celeba":
        return dime_celeba_augmentation(size)
    return None
