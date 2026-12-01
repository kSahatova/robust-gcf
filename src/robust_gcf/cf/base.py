"""The interface a CF method implements to be run by `cf.generate.generate_cfs`.

    class DiME(CFMethod):
        name = "dime"
        value_range = "-11"          # DiME works on [-1, 1]
        two_class = True             # its guidance uses softmax over 2 logits

        def setup(self, ctx, classifier, device):
            super().setup(ctx, classifier, device)
            self.diffusion = load_dime_ddpm(...)

        def generate_batch(self, x, seed):
            x_cf = dime_sample(self.diffusion, self.classifier, x, ...)
            return x_cf, [{"lambda_c": 8}] * len(x)

Contract:
  * `generate_batch` receives factuals in `value_range`, shape (B, C, R, R) with
    R = `resolution` (None: the evaluation-set resolution, 128), and returns CFs in the same
    range and shape, optionally with one JSON-serializable extras dict per image.
  * `self.classifier` is M0 in the method's convention with the decision threshold moved to
    logit 0 (ThresholdCentered): a method's own argmax / `z > 0` / `p > 0.5` decision agrees
    with the stored threshold. Validity is judged afterwards on the raw M0, not by the method.
  * Direction is always positive -> negative (target class = label 0 = logit < 0).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

BatchResult = Union[torch.Tensor, Tuple[torch.Tensor, List[Dict[str, Any]]]]


class CFMethod(ABC):
    name: str = "unnamed"
    value_range: str = "01"  # "01" | "-11"
    two_class: bool = False  # classifier returns (B, 2) logits [0, z'] instead of z'
    resolution: Optional[int] = None  # None = evaluation-set resolution

    def setup(self, ctx, classifier: torch.nn.Module, device: torch.device) -> None:
        """Load checkpoints etc. Called once before generation."""
        self.ctx, self.classifier, self.device = ctx, classifier, device

    @abstractmethod
    def generate_batch(self, x: torch.Tensor, seed: int) -> BatchResult:
        ...

    def config(self) -> Dict[str, Any]:
        """Hyperparameters recorded in run.json. Override to add more."""
        return {k: v for k, v in vars(self).items()
                if not k.startswith("_") and isinstance(v, (int, float, str, bool, type(None)))}
