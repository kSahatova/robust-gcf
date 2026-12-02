"""The two losses of GCD. `logit` is the classifier's logit for the positive class (CF source)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def counterfactual_loss(logit: torch.Tensor, lpips: torch.Tensor, weight_logit: float = 1.0,
                        weight_lpips: float = 0.0) -> torch.Tensor:
    """Per image; lower = further towards the negative class (and closer to the source image)."""
    return weight_logit * logit + weight_lpips * lpips


def proxy_loss(predicted_logit, predicted_lpips, logit, lpips, weight_logit: float = 1.0,
               weight_lpips: float = 3.0) -> torch.Tensor:
    """Regression loss of the proxy (upstream weights)."""
    return (weight_logit * F.mse_loss(predicted_logit, logit)
            + weight_lpips * F.mse_loss(predicted_lpips, lpips))
