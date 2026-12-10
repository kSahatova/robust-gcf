"""The interface a CF method implements to be run by `cf.generate.generate_cfs`.
Each method lives in cf_methods/{name}/wrapper.py with `build_method(**settings) -> CFMethod`.

    class MyMethod(CFMethod):
        name = "my_method"
        value_range = "-11"          # works on [-1, 1]
        two_class = True             # its loss uses softmax over 2 logits

        def setup(self, ctx, classifier, device):
            super().setup(ctx, classifier, device)
            self.generator = load_generator(...)

        def generate_batch(self, x):
            x_cf = my_search(self.generator, self.classifier, x, ...)
            return x_cf, [{"step_size": 0.5}] * len(x)

(cf_methods/dime/wrapper.py is a full example.)

Contract:
  * `generate_batch` receives factuals in `value_range`, shape (B, C, R, R) with
    R = `resolution` (None: the evaluation-set resolution, 128), and returns CFs in the same
    range and shape, optionally with one JSON-serializable extras dict per image.
  * Randomness comes from torch's global generator. A method that draws random numbers sets
    `stochastic = True`: `generate_cfs` then explains it one image at a time and seeds torch
    from (run seed, eval_id) before each image, so an image gets the same draws whatever the
    batch, the input set (clean or perturbed) or the images left out (needed for E1).
    Deterministic methods run in batches.
  * `self.classifier` is M0 in the method's convention with the decision threshold moved to
    logit 0 (ThresholdCentered): a method's own argmax / `z > 0` / `p > 0.5` decision agrees
    with the stored threshold. Validity is judged afterwards on the raw M0, not by the method.
  * Direction is always positive -> negative (target class = label 0 = logit < 0).
  * `reconstruct` (optional): the same pipeline with no edit, e.g. decode(encode(x)).
"""
from __future__ import annotations

import importlib
import importlib.util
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
    stochastic: bool = False  # draws random numbers: run one image at a time, seeded by eval_id

    def setup(self, ctx, classifier: torch.nn.Module, device: torch.device) -> None:
        """Load checkpoints etc. Called once before generation."""
        self.ctx, self.classifier, self.device = ctx, classifier, device

    @abstractmethod
    def generate_batch(self, x: torch.Tensor) -> BatchResult:
        ...

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """The method's generative model applied to `x` with no edit (same range, shape and
        randomness as `generate_batch`): the baseline E1 compares CFs against, as a CF can be no
        more stable than the reconstruction it is built from. Optional."""
        raise NotImplementedError(f"{self.name} has no reconstruction")

    def config(self) -> Dict[str, Any]:
        """Hyperparameters recorded in config.json. Override to add more."""
        return {k: v for k, v in vars(self).items()
                if not k.startswith("_") and isinstance(v, (int, float, str, bool, type(None)))}


def load_method(name: str, **settings) -> CFMethod:
    """The method in cf_methods/{name}/wrapper.py, which must define
    `build_method(**settings) -> CFMethod`. `settings` override the method's defaults
    (e.g. render_steps=20 for GCD).

    The repository root must be importable (run from it, or add it to sys.path).
    """
    module_name = f"cf_methods.{name}.wrapper"
    try:
        found = importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:  # no folder cf_methods/{name}
        found = False
    if not found:
        raise FileNotFoundError(f"cf_methods/{name}/wrapper.py does not exist")
    return importlib.import_module(module_name).build_method(**settings)
