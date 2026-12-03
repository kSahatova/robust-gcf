"""Everything a CF method needs to know about one task, resolved from the saved M0.

The classifier artifact (meta.json, config.yaml) is the single source of truth: it fixes the
target, the cache (resolution + crop) and the decision threshold, so CF-method environments
need neither Hydra nor the configs/ folder.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import torch
from torch import nn

from robust_gcf.core.paths import DEFAULT_CROP, cache_dir
from robust_gcf.core.schemas import TargetSpec
from robust_gcf.data.datasets import ImageCache
from robust_gcf.models import (ClassifierWrapper, FromMinusOneOne, ThresholdCentered,
                               TwoClassLogits, load_classifier)
from robust_gcf.models.checkpoint import META_FILE, MODEL_FILE

VALUE_RANGES = ("01", "-11")


def default_data_root() -> Path:
    return Path(os.environ.get("ROBUST_GCF_DATA", "data"))


def cache_crop(clf_dir: Path, dataset: str) -> str:
    """Crop the classifier was trained with, from its resolved config.yaml
    (DEFAULT_CROP if the file or the key is missing)."""
    cfg = clf_dir / "config.yaml"
    if cfg.exists():
        try:
            import yaml

            crop = ((yaml.safe_load(cfg.read_text(encoding="utf-8")) or {})
                    .get("dataset", {}).get("crop"))
            if crop:
                return str(crop)
        except ImportError:
            pass
    return DEFAULT_CROP[dataset]


@dataclass
class TaskContext:
    target: TargetSpec
    classifier_dir: Path
    data_root: Path
    outputs_root: Path
    variant: str
    crop: str
    resolution: int  # cache resolution M0 was trained on (= evaluation-set resolution)
    threshold: float

    @property
    def dataset(self) -> str:
        return self.target.dataset

    @property
    def name(self) -> str:
        return self.target.name

    def cache(self, resolution: Optional[int] = None) -> ImageCache:
        """The task's image cache; another `resolution` (e.g. 256 for GCD) uses the same crop."""
        path = cache_dir(self.data_root, self.dataset, resolution or self.resolution, self.crop)
        try:
            return ImageCache(path)
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"{e}. Build it first, e.g. python -m robust_gcf.data.explore --target {self.name} "
                f"--resolution {resolution or self.resolution}") from None

    def classifier(self, device: Union[str, torch.device] = "cpu") -> ClassifierWrapper:
        """Raw M0, frozen: input [0, 1], output the positive-class logit. Use it for validity."""
        return load_classifier(self.classifier_dir, map_location="cpu").to(device)

    def method_classifier(self, value_range: str = "01", two_class: bool = False,
                          device: Union[str, torch.device] = "cpu") -> nn.Module:
        """M0 in the convention a CF method expects, decision threshold moved to logit 0.

        value_range "01" | "-11": input range the method feeds in.
        two_class: return (B, 2) logits [0, z'] (softmax/argmax methods) instead of z'.
        Order: TwoClassLogits(FromMinusOneOne(ThresholdCentered(m))); TwoClassLogits must
        stay outermost (see models.wrapper.ThresholdCentered).
        """
        if value_range not in VALUE_RANGES:
            raise ValueError(f"value_range must be one of {VALUE_RANGES}, got {value_range!r}")
        model: nn.Module = ThresholdCentered(self.classifier(device))
        if value_range == "-11":
            model = FromMinusOneOne(model)
        if two_class:
            model = TwoClassLogits(model)
        return model.eval()


def load_task(task: str, outputs_root="outputs", data_root=None, variant: str = "m0") -> TaskContext:
    """Resolve `task` (e.g. "celeba_young") from outputs/classifiers/*/{task}/{variant}/."""
    outputs_root = Path(outputs_root)
    hits = [d for d in (outputs_root / "classifiers").glob(f"*/{task}/{variant}")
            if (d / META_FILE).exists() and (d / MODEL_FILE).exists()]
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one classifier at {outputs_root}/classifiers/*/{task}/{variant}, "
                                f"found {len(hits)}")
    d = hits[0]
    from robust_gcf.core.schemas import ClassifierMeta

    meta = ClassifierMeta.load(d / META_FILE)
    return TaskContext(target=meta.target, classifier_dir=d,
                       data_root=Path(data_root) if data_root else default_data_root(),
                       outputs_root=outputs_root, variant=variant,
                       crop=cache_crop(d, meta.target.dataset),
                       resolution=int(meta.cache_resolution), threshold=float(meta.threshold))


def pick_device(device: Optional[str] = None) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
