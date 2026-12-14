"""COIN (Shvetsov et al., counterfactual inpainting) as a `CFMethod`: one pass of a GAN trained
against M0 (cf_methods/coin/train.py).

Per batch: x_cf = I_f(x, inpaint), the explainer conditioned to remove what makes M0 call the image
positive (upstream v2 conditions on M0's own bin, which is "inpaint" for every factual here, as
they are all M0-positive). No optimization, no classifier call and no randomness at generation:
the method is deterministic. `reconstruct` is I_f(x, identity), the same network asked to keep
the image.

Needs outputs/coin/{target}/{variant}/ (model.pt, config.json) from cf_methods/coin/train.py.
"""
from __future__ import annotations

import torch

from cf_methods.coin.model import IDENTITY, INPAINT, coin_dir, load_coin
from robust_gcf.cf.base import CFMethod


def build_method(**settings) -> "COIN":
    return COIN(**settings)


class COIN(CFMethod):
    name = "coin"
    value_range = "-11"

    def setup(self, ctx, classifier, device) -> None:
        super().setup(ctx, classifier, device)
        self._explainer = load_coin(coin_dir(ctx), map_location=device)

    def _explain(self, x: torch.Tensor, condition: int) -> torch.Tensor:
        conditions = torch.full((len(x),), condition, dtype=torch.long, device=x.device)
        return self._explainer(x, conditions).float().clamp(-1, 1)

    @torch.no_grad()
    def generate_batch(self, x):
        return self._explain(x, INPAINT)

    @torch.no_grad()
    def reconstruct(self, x):
        return self._explain(x, IDENTITY)
