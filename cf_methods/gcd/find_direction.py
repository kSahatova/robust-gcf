"""Find GCD's global direction for one task (paper, Algorithms 1 and 2). Run from the repository root:

    python -m cf_methods.gcd.find_direction --task celeba_smiling

    1. Draw one source image from the validation split, by the evaluation-set rule (label 1,
       centered confidence >= 0.7). The test split is not used.
    2. Each iteration: render the source with randomly shifted semantic latents, score the images
       (logit, LPIPS), fit a new proxy on all samples so far; its negative gradient at the source
       is that iteration's direction.
    3. Keep the last direction (its proxy saw every sample) and check it on other validation
       images with GCD's line search. The check only reports; it chooses nothing.

--reuse-search skips step 2 and takes the directions from an earlier search.pt.

Output: outputs/gcd/{target}/{variant}/
    direction.pt    (512,) unit vector; stepping along +direction lowers the logit
    direction.json  settings, source image, agreement of successive directions, validation check
    search.pt       samples, all directions and the source image, updated after each iteration
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

from cf_methods.gcd.losses import counterfactual_loss
from cf_methods.gcd.proxy import ProxyMLP, train_proxy
from cf_methods.gcd.wrapper import GCD, direction_path
from robust_gcf.core.task import load_task, pick_device
from robust_gcf.data.evalset import score_positives, select_evalset
from robust_gcf.data.preprocessing import to_float_chw, to_minus_one_one

MIN_CONFIDENCE = 0.7  # as for the evaluation set


def main():
    args = parse_args()
    ctx = load_task(args.task, args.outputs_root, args.data_root)
    out = direction_path(ctx)
    search_file = out.parent / "search.pt"
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"{out} exists; pass --overwrite to replace it")
    if args.reuse_search and not search_file.exists():
        raise FileNotFoundError(f"--reuse-search: {search_file} does not exist")

    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    method = GCD(n_step_sizes=args.n_step_sizes, encode_steps=args.encode_steps, render_steps=args.render_steps,
                 render_batch_size=args.render_batch_size)
    method.load_models(ctx, ctx.method_classifier(method.value_range, method.two_class, device), device)

    candidates = draw_validation_indices(ctx, 1 + args.n_validation, args.seed, device)
    if args.reuse_search:
        search = torch.load(search_file, map_location=device, weights_only=True)
        directions, source_index = search["directions"], saved_source_index(search, out.with_suffix(".json"))
    else:
        source_index = candidates[0]
        out.parent.mkdir(parents=True, exist_ok=True)
        directions = search_directions(method, load_images(ctx, [source_index], device), args.n_iterations,
                                       args.n_samples, args.radius, save_to=search_file,
                                       source_cache_index=source_index)
    validation_indices = [i for i in candidates if i != source_index][:args.n_validation]
    direction = directions[-1]
    summary, per_image = check_direction(method, direction, load_images(ctx, validation_indices, device))

    torch.save(direction.cpu(), out)
    out.with_suffix(".json").write_text(json.dumps({
        "settings": vars(args), "method_config": method.config(), "source_cache_index": source_index,
        "cosine_with_previous_direction": [round(float(a @ b), 3) for a, b in zip(directions, directions[1:])],
        "validation": summary,
        "validation_images": [{"cache_index": i, **e} for i, e in zip(validation_indices, per_image)],
    }, indent=2), encoding="utf-8")
    print(f"[gcd] last direction of {len(directions)} -> {out}; validation: {summary}")


def draw_validation_indices(ctx, n: int, seed: int, device) -> List[int]:
    """Cache indices of n validation images chosen by the evaluation-set rule."""
    candidates, logits = score_positives(ctx, "val", device=device)
    rows, _ = select_evalset(candidates, logits, ctx.threshold, n, MIN_CONFIDENCE, seed)
    return [int(i) for i in rows["cache_index"]]


def load_images(ctx, cache_indices: Sequence[int], device) -> torch.Tensor:
    """Images from the task's cache, in [-1, 1]."""
    cache = ctx.cache()
    images = torch.stack([to_float_chw(cache.images[i]) for i in cache_indices])
    return to_minus_one_one(images).to(device)


def saved_source_index(search: dict, json_file: Path) -> int:
    """The source image of an earlier search (older search.pt files lack it; their direction.json has it)."""
    if search.get("source_cache_index") is not None:
        return int(search["source_cache_index"])
    return int(json.loads(json_file.read_text(encoding="utf-8"))["source"]["cache_index"])


def sample_shifts(n: int, dim: int, radius: float, device) -> torch.Tensor:
    """Random directions with norms uniform in [0, radius] (upstream's `uniform_norm`)."""
    unit = F.normalize(torch.randn(n, dim, device=device), dim=1)
    return unit * torch.rand(n, 1, device=device) * radius


def search_directions(method: GCD, source: torch.Tensor, n_iterations: int, n_samples: int, radius: float,
                      save_to: Optional[Path] = None, source_cache_index: Optional[int] = None) -> torch.Tensor:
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
        new_flips = int((all_logits[-n_samples:] < 0).sum())
        tqdm.write(f"[gcd] iteration {iteration}: {new_flips} of {n_samples} new samples flipped")
        if save_to is not None:
            torch.save({"shifts": all_shifts.cpu(), "logits": all_logits.cpu(), "lpips": all_distances.cpu(),
                        "directions": torch.stack(directions).cpu(), "source_cache_index": source_cache_index},
                       save_to)
    progress.close()
    return torch.stack(directions)


def proxy_direction(proxy: ProxyMLP, latent_dim: int, lpips_weight: float) -> torch.Tensor:
    """Unit vector along which the proxy's counterfactual loss falls fastest at the source (shift 0)."""
    device = next(proxy.parameters()).device
    shift = torch.zeros(1, latent_dim, device=device, requires_grad=True)
    loss = counterfactual_loss(*proxy(shift), weight_lpips=lpips_weight).sum()
    gradient = torch.autograd.grad(loss, shift)[0][0]
    return -F.normalize(gradient, dim=0)


def check_direction(method: GCD, direction: torch.Tensor, images: torch.Tensor) -> Tuple[dict, List[dict]]:
    """(summary, one extras dict per image): GCD's line search along `direction` for each image."""
    semantic, noise = method.encode(images)
    progress = tqdm(zip(images, semantic, noise), total=len(images), desc="validation", unit="image")
    per_image = [method.explain(*image, direction)[1] for image in progress]
    flip_steps = [e["smallest_flip_step"] for e in per_image if e["smallest_flip_step"] is not None]
    summary = {
        "flip_rate": fmean(e["logit"] < 0 for e in per_image),
        "mean_step_size": fmean(e["step_size"] for e in per_image),
        "mean_smallest_flip_step": fmean(flip_steps) if flip_steps else None,
        "mean_logit": fmean(e["logit"] for e in per_image),
        "mean_lpips": fmean(e["lpips"] for e in per_image)}
    return summary, per_image


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-iterations", type=int, default=8)
    ap.add_argument("--n-samples", type=int, default=1024, help="rendered images per iteration")
    ap.add_argument("--radius", type=float, default=4.0, help="largest latent shift (paper's ablation: 4 is best)")
    ap.add_argument("--reuse-search", action="store_true", help="take the directions from an earlier search.pt")
    ap.add_argument("--n-validation", type=int, default=16, help="validation images that check the direction")
    ap.add_argument("--n-step-sizes", type=int, default=16, help="line-search steps of the validation check")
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
