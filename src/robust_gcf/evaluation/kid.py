"""Plausibility of CFs: Kernel Inception Distance (KID) to real images of the CF class.

KID is the unbiased squared MMD between Inception-v3 pool features (2048-d, the FID network of
torch-fidelity, via torchmetrics) with the polynomial kernel k(a, b) = (a.b / d + 1)^3
(Binkowski et al., 2018). Unlike FID it is unbiased for small sets, which matters here: each
method has only a few dozen CFs per task. Lower is better; about 0 when the CFs look like the
reference images.

Reference set: `REFERENCE_SIZE` real test images with label 0 (the class every CF should reach),
drawn with a fixed seed, at the M0 cache resolution like the CFs. The 95% interval resamples the
CFs (bootstrap), with the reference set fixed.
"""
from __future__ import annotations

import numpy as np
import torch

from robust_gcf.data.datasets import target_frame

REFERENCE_SIZE = 1000
N_BOOTSTRAP = 1000


@torch.no_grad()
def inception_features(images: np.ndarray, device="cpu", batch_size: int = 50) -> np.ndarray:
    """(N, 2048) features of float images (N, C, R, R) in [0, 1]; grayscale is repeated to RGB."""
    from torchmetrics.image.fid import NoTrainInceptionV3
    net = NoTrainInceptionV3(name="inception-v3-compat", features_list=["2048"]).to(device).eval()
    out = []
    for i in range(0, len(images), batch_size):
        x = torch.from_numpy(np.asarray(images[i:i + batch_size], dtype=np.float32))
        x = (x * 255).round().clamp(0, 255).to(torch.uint8)  # the network expects uint8 images
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        out.append(net(x.to(device)).double().cpu())
    return torch.cat(out).numpy()


def kid(a: np.ndarray, b: np.ndarray) -> float:
    """Unbiased squared MMD between feature sets a (m, d) and b (n, d), polynomial kernel."""
    d = a.shape[1]
    k_aa, k_bb, k_ab = ((x @ y.T / d + 1) ** 3 for x, y in ((a, a), (b, b), (a, b)))
    m, n = len(a), len(b)
    return float((k_aa.sum() - np.trace(k_aa)) / (m * (m - 1))
                 + (k_bb.sum() - np.trace(k_bb)) / (n * (n - 1)) - 2 * k_ab.mean())


def kid_with_interval(cf_features: np.ndarray, reference_features: np.ndarray,
                      n_bootstrap: int = N_BOOTSTRAP, seed: int = 0):
    """(KID, lower, upper): KID of all CFs, and the 2.5 / 97.5 percentiles over bootstrap
    resamples of the CFs. Within a resample, pairs of copies of the same CF are left out of the
    CF-CF term, as the unbiased estimator leaves out i = j; otherwise the copies inflate KID."""
    d, m = cf_features.shape[1], len(cf_features)
    k_aa = (cf_features @ cf_features.T / d + 1) ** 3
    k_ab = ((cf_features @ reference_features.T / d + 1) ** 3).mean(1)  # per CF
    k_bb = (reference_features @ reference_features.T / d + 1) ** 3
    n = len(reference_features)
    reference_term = (k_bb.sum() - np.trace(k_bb)) / (n * (n - 1))

    def estimate(idx):
        distinct = idx[:, None] != idx[None, :]
        return k_aa[np.ix_(idx, idx)][distinct].mean() + reference_term - 2 * k_ab[idx].mean()

    rng = np.random.default_rng(seed)
    samples = [estimate(rng.integers(0, m, m)) for _ in range(n_bootstrap)]
    return float(estimate(np.arange(m))), *np.percentile(samples, [2.5, 97.5])


def reference_images(ctx, n: int = REFERENCE_SIZE, seed: int = 0) -> np.ndarray:
    """`n` real test images of label 0, float (n, C, R, R) in [0, 1], drawn with `seed`."""
    cache = ctx.cache()
    frame = target_frame(cache, ctx.target)
    candidates = frame.loc[(frame["split"] == "test") & (frame["label"] == 0), "cache_index"].to_numpy()
    rng = np.random.default_rng(seed)
    picked = np.sort(rng.choice(candidates, size=min(n, len(candidates)), replace=False))
    return cache.images[picked].transpose(0, 3, 1, 2).astype(np.float32) / 255
