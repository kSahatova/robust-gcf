"""Find GCD's global direction for one task (paper, Algorithms 1 and 2). Run from the repository root:

    python -m cf_methods.gcd.find_direction --task celeba_smiling

    1. Draw one source image and a few selection images from the validation split, by the
       evaluation-set rule (label 1, centered confidence >= 0.7). The test split is not used.
    2. Each iteration: render the source with randomly shifted semantic latents, score the images
       (logit, LPIPS), fit a new proxy on all samples so far; its negative gradient at the source
       is that iteration's direction.
    3. Keep the direction with the highest flip rate on the selection images (ties: lowest
       counterfactual loss).

Output: outputs/gcd/{target}/{variant}/
    direction.pt    (512,) unit vector; stepping along +direction lowers the logit
    direction.json  settings, source image and the result of every iteration
    search.pt       samples and all directions, updated after each iteration
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
from tqdm import tqdm

from cf_methods.gcd.losses import counterfactual_loss
from cf_methods.gcd.proxy import train_proxy
from cf_methods.gcd.wrapper import GCD, direction_path
from robust_gcf.core.task import load_task, pick_device
from robust_gcf.data.evalset import score_positives, select_evalset
from robust_gcf.data.preprocessing import to_float_chw, to_minus_one_one

MIN_CONFIDENCE = 0.7  # as for the evaluation set


def main():
    args = parse_args()
    ctx = load_task(args.task, args.outputs_root, args.data_root)
    out = direction_path(ctx)
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"{out} exists; pass --overwrite to replace it")

    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    method = GCD(n_step_sizes=args.n_step_sizes, 
                 encode_steps=args.encode_steps,
                 render_steps=args.render_steps,
                 render_batch_size=args.render_batch_size)
    method.load_models(ctx, ctx.method_classifier(method.value_range, method.two_class, device), device)

    images, rows = draw_validation_images(ctx, 1 + args.n_selection, args.seed, device)
    out.parent.mkdir(parents=True, exist_ok=True)
    directions = search_directions(method, images[:1], args.n_iterations, args.n_samples, args.radius,
                                   save_to=out.parent / "search.pt")
    results = evaluate_directions(method, directions, images[1:])
    best = max(range(len(results)), key=lambda i: (results[i]["flip_rate"], -results[i]["mean_loss"]))

    torch.save(directions[best].cpu(), out)
    out.with_suffix(".json").write_text(json.dumps({
        "settings": vars(args), "method_config": method.config(),
        "source": {"cache_index": int(rows["cache_index"].iloc[0]), "image_id": str(rows["image_id"].iloc[0])},
        "selection_cache_indices": rows["cache_index"].iloc[1:].tolist(),
        "chosen_iteration": best, "iterations": results}, indent=2), encoding="utf-8")
    print(f"[gcd] iteration {best} chosen: {results[best]} -> {out}")


def draw_validation_images(ctx, n: int, seed: int, device):
    """(images in [-1, 1], their rows): n validation images chosen by the evaluation-set rule."""
    candidates, logits = score_positives(ctx, "val", device=device)
    rows, _ = select_evalset(candidates, logits, ctx.threshold, n, MIN_CONFIDENCE, seed)
    cache = ctx.cache()
    images = torch.stack([to_float_chw(cache.images[i]) for i in rows["cache_index"]])
    return to_minus_one_one(images).to(device), rows


def sample_shifts(n: int, dim: int, radius: float, device) -> torch.Tensor:
    """Random directions with norms uniform in [0, radius] (upstream's `uniform_norm`)."""
    unit = F.normalize(torch.randn(n, dim, device=device), dim=1)
    return unit * torch.rand(n, 1, device=device) * radius


def search_directions(method: GCD, source: torch.Tensor, n_iterations: int, n_samples: int, radius: float,
                      save_to=None) -> torch.Tensor:
    """(n_iterations, latent dim): the unit direction found after each iteration.

    source: one image, shape (1, C, R, R).
    """
    semantic, noise = method.encode(source)
    shifts, logits, distances, directions = [], [], [], []
    progress = tqdm(total=n_iterations * n_samples, desc="search", unit="sample")
    for iteration in range(n_iterations):
        new_shifts = sample_shifts(n_samples, semantic.shape[1], radius, source.device)
        for chunk in new_shifts.split(method.render_batch_size):
            chunk_logits, chunk_distances = method.score(method.render(noise[0], semantic + chunk), source[0])
            for collected, new in ((shifts, chunk), (logits, chunk_logits), (distances, chunk_distances)):
                collected.append(new)
            progress.update(len(chunk))
        all_shifts, all_logits, all_distances = torch.cat(shifts), torch.cat(logits), torch.cat(distances)

        proxy = train_proxy(all_shifts, all_logits, all_distances)
        directions.append(proxy_direction(proxy, semantic.shape[1], method.lpips_weight))
        tqdm.write(f"[gcd] iteration {iteration}: {len(all_shifts)} samples, {int((all_logits < 0).sum())} flipped")
        if save_to is not None:
            torch.save({"shifts": all_shifts.cpu(), "logits": all_logits.cpu(), "lpips": all_distances.cpu(),
                        "directions": torch.stack(directions).cpu()}, save_to)
    progress.close()
    return torch.stack(directions)


def proxy_direction(proxy, latent_dim: int, lpips_weight: float) -> torch.Tensor:
    """Unit vector along which the proxy's counterfactual loss falls fastest at the source (shift 0)."""
    device = next(proxy.parameters()).device
    shift = torch.zeros(1, latent_dim, device=device, requires_grad=True)
    loss = counterfactual_loss(*proxy(shift), weight_lpips=lpips_weight).sum()
    gradient = torch.autograd.grad(loss, shift)[0][0]
    return -F.normalize(gradient, dim=0)


def evaluate_directions(method: GCD, directions: torch.Tensor, images: torch.Tensor) -> list:
    """Flip rate and mean counterfactual loss of each direction on `images` (line search as in GCD)."""
    encoded = list(zip(images, *method.encode(images)))
    results = []
    progress = tqdm(total=len(directions) * len(images), desc="selection", unit="image")
    for direction in directions:
        extras = []
        for image in encoded:
            extras.append(method.explain(*image, direction)[1])
            progress.update()
        losses = [counterfactual_loss(e["logit"], e["lpips"], weight_lpips=method.lpips_weight) for e in extras]
        results.append({"flip_rate": sum(e["logit"] < 0 for e in extras) / len(extras),
                        "mean_loss": sum(losses) / len(losses)})
        tqdm.write(f"[gcd] direction {len(results) - 1}: {results[-1]}")
    progress.close()
    return results


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-iterations", type=int, default=8)
    ap.add_argument("--n-samples", type=int, default=1024, help="rendered images per iteration")
    ap.add_argument("--radius", type=float, default=4.0, help="largest latent shift (paper's ablation: 4 is best)")
    ap.add_argument("--n-selection", type=int, default=16, help="validation images that choose the direction")
    ap.add_argument("--n-step-sizes", type=int, default=16, help="line-search steps during selection")
    ap.add_argument("--encode-steps", type=int, default=250)
    ap.add_argument("--render-steps", type=int, default=100)
    ap.add_argument("--render-batch-size", type=int, default=64)
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    main()
