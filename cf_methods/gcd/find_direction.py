"""Find GCD's global direction for one task: the 5-source protocol (paper, Algorithms 1 and 2, in
the setting of its ablations). Run from the repository root:

    python -m cf_methods.gcd.find_direction --task celeba_smiling

    1. Draw validation images by the evaluation-set rule (label 1, centered confidence >= 0.7; the
       test split, and so the evaluation set, is never used), shuffle them with the seed and split
       them into 5 sources, 128 selection images and 64 held-out images.
    2. Per source: render it with randomly shifted semantic latents, score the renders with M0
       through the method's classifier wrapper (logit centered at the task threshold) and LPIPS,
       and fit a new proxy on all samples after each iteration. Candidates of the source: the
       g-direction (negative proxy gradient after the last iteration) and the top h-directions.
    3. Selection by flip rate: an image flips along a direction if M0's centered logit is below 0
       at any of the coarse step sizes (default 0.75, 1.5, 2.25, 3). Round 1: every candidate on the
       first 32 selection images. Round 2: every g-direction and the best h-directions of round 1
       on the other 96. The candidate with the highest flip rate on all 128 is frozen.
    4. Held-out check: the frozen direction on the 64 held-out images, with the same flip test,
       so its flip rate is free of the bias of choosing the best of many candidates.

h-directions follow upstream (`get_grads_dict`): eigenvectors of the Hessian of the proxy's logit
(not of logit + LPIPS) at the source, ordered by |eigenvalue|. Upstream fixes each one's sign from
its eigenvalue; here the proxy decides: the sign whose largest step gives the lower logit.

Every stage is saved as soon as it is computed, and rerunning the same command resumes from the
saved files. With an existing direction.pt, --overwrite only redoes the choice from the saved
files; to start from scratch, delete the folder.

Output: outputs/gcd/{target}/{variant}/
    find_direction.log    the stages of every run (appended), with timings and flip rates
    direction.pt          (512,) unit vector; stepping along +direction lowers the logit
    direction.json        settings, images, flip rates of every candidate, source sensitivity,
                          held-out check
    sources/source{k}.pt  samples, the direction after each iteration and the last proxy of source k
    encodings.pt          semantic latents and noise of the selection and held-out images
    selection.pt          centered logits (image, candidate, step size) of the selection
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

from cf_methods.gcd.losses import counterfactual_loss
from cf_methods.gcd.proxy import ProxyMLP, train_proxy
from cf_methods.gcd.wrapper import GCD, direction_path
from robust_gcf.core.logs import setup_logging
from robust_gcf.core.task import load_task, pick_device
from robust_gcf.data.evalset import score_positives, select_evalset
from robust_gcf.data.preprocessing import to_float_chw, to_minus_one_one

MIN_CONFIDENCE = 0.7  # as for the evaluation set
DUPLICATE_COSINE = 0.95  # an h-direction this close to its source's g-direction adds nothing new

log = logging.getLogger(__name__)


def main():
    args = parse_args()
    ctx = load_task(args.task, args.outputs_root, args.data_root)
    out = direction_path(ctx)
    if out.exists() and not args.overwrite:
        raise FileExistsError(f"{out} exists; pass --overwrite to redo the choice from the saved files")
    folder = out.parent
    setup_logging(folder / "find_direction.log")
    started = time.perf_counter()
    device = pick_device(args.device)
    log.info(f"{ctx.name}/{ctx.variant} on {device}: {args.n_sources} sources, {args.n_selection} selection and "
             f"{args.n_heldout} held-out images, {args.n_iterations} x {args.n_samples} samples per source, "
             f"{args.render_steps} render steps; output {folder}")
    log.info(f"settings: {vars(args)}")
    method = GCD(encode_steps=args.encode_steps, render_steps=args.render_steps,
                 render_batch_size=args.render_batch_size)
    method.load_models(ctx, ctx.method_classifier(method.value_range, method.two_class, device), device)
    log.info(f"DiffAE ({method._autoencoder.image_size} px), M0 and LPIPS loaded in {minutes(started)}")

    sources, selection, heldout = split_images(
        draw_validation_indices(ctx, args.n_sources + args.n_selection + args.n_heldout, args.seed, device),
        args.n_sources, args.n_selection, args.seed)
    log.info(f"validation images drawn by the evaluation-set rule; sources (cache index): {sources}")

    # 2. one search per source; candidates: its g-direction, then its h-directions
    directions, names, eigenvalues, successive_cosines = [], [], [], []
    for k, index in enumerate(sources):
        log.info(f"source {k + 1} of {len(sources)} (cache index {index}): search")
        source_started = time.perf_counter()
        found, proxy = search_directions(
            method, load_images(ctx, [index], device), args.n_iterations, args.n_samples, args.radius,
            save_to=folder / "sources" / f"source{k}.pt", source_cache_index=index, seed=source_seed(args.seed, k))
        h, values = h_directions(proxy, found.shape[1], args.n_h, args.flip_steps[-1])
        cosines_with_g = h @ found[-1]
        log.info(f"source {k + 1} done in {minutes(source_started)}: h eigenvalues "
                 f"{[round(float(v), 4) for v in values]}, cosine with the g-direction "
                 f"{[round(float(c), 3) for c in cosines_with_g]}")
        for j, cosine in enumerate(cosines_with_g):
            if abs(cosine) > DUPLICATE_COSINE:
                log.warning(f"s{k}_h{j + 1} nearly repeats s{k}_g (cosine {float(cosine):.3f}): "
                            f"it costs selection renders without adding a new direction")
        directions += [found[-1], *h]
        names += [f"s{k}_g"] + [f"s{k}_h{j + 1}" for j in range(len(h))]
        eigenvalues += [None] + [round(float(v), 4) for v in values]
        successive_cosines.append([round(float(a @ b), 3) for a, b in zip(found, found[1:])])
    directions = torch.stack(directions)
    is_g = torch.tensor([name.endswith("_g") for name in names])

    # 3. selection, on images encoded once
    semantic, noise = encode_images(method, ctx, selection + heldout, device, folder / "encodings.pt")
    steps = torch.tensor(args.flip_steps, device=device)
    logits, kept = run_selection(method, directions, is_g, semantic[:len(selection)], noise[:len(selection)],
                                 steps, args.n_round1, args.n_keep_h, folder / "selection.pt", names)
    chosen = choose_direction(logits, kept)
    log.info(f"chosen: {names[chosen]}, flip rate {float(flip_rates(logits)[chosen]):.3f} on {len(selection)} "
             f"selection images; held-out check on {len(heldout)} images")

    # 4. held-out check of the frozen direction
    heldout_logits = torch.stack([
        flip_logits(method, s.to(device), n.to(device), directions[chosen:chosen + 1], steps).cpu()
        for s, n in tqdm(zip(semantic[len(selection):], noise[len(selection):]), total=len(heldout),
                         desc="held-out", unit="image")])

    torch.save(directions[chosen].cpu(), out)
    summary = summarize(args, method, sources, selection, heldout, names, eigenvalues, directions, is_g,
                        logits, kept, chosen, heldout_logits, successive_cosines)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sensitivity = summary["source_sensitivity"]
    g_cosines = [c for i, row in enumerate(sensitivity["g_cosines"]) for c in row[i + 1:]]
    log.info(f"source sensitivity: g flip rates {sensitivity['g_flip_rates']}"
             + (f", cosines between g-directions {min(g_cosines):.3f} to {max(g_cosines):.3f}" if g_cosines else ""))
    log.info(f"done in {minutes(started)}: {names[chosen]}, flip rate {summary['chosen']['flip_rate_selection']:.3f} "
             f"(selection), {summary['heldout']['flip_rate']:.3f} (held-out) -> {out}")


def minutes(since: float) -> str:
    """Time since `since` (time.perf_counter), as minutes or hours."""
    elapsed = (time.perf_counter() - since) / 60
    return f"{elapsed:.1f} min" if elapsed < 90 else f"{elapsed / 60:.1f} h"


# ---------------------------------------------------------------- images

def draw_validation_indices(ctx, n: int, seed: int, device) -> List[int]:
    """Cache indices of n validation images chosen by the evaluation-set rule."""
    candidates, logits = score_positives(ctx, "val", num_workers=0, device=device)
    rows, _ = select_evalset(candidates, logits, ctx.threshold, n, MIN_CONFIDENCE, seed)
    return [int(i) for i in rows["cache_index"]]


def split_images(indices: Sequence[int], n_sources: int, n_selection: int, seed: int):
    """(sources, selection, held-out): the indices shuffled with `seed`, then cut in three
    (select_evalset returns them sorted by cache index)."""
    order = torch.randperm(len(indices), generator=torch.Generator().manual_seed(seed)).tolist()
    shuffled = [int(indices[i]) for i in order]
    return (shuffled[:n_sources], shuffled[n_sources:n_sources + n_selection],
            shuffled[n_sources + n_selection:])


def load_images(ctx, cache_indices: Sequence[int], device) -> torch.Tensor:
    """Images from the task's cache, in [-1, 1]."""
    cache = ctx.cache()
    images = torch.stack([to_float_chw(cache.images[i]) for i in cache_indices])
    return to_minus_one_one(images).to(device)


def encode_images(method: GCD, ctx, cache_indices: List[int], device, save_to: Path):
    """(semantic latents, noise) on the CPU, encoded once and kept in `save_to`."""
    if save_to.exists():
        saved = torch.load(save_to, weights_only=True)
        if saved["cache_indices"] == cache_indices:
            log.info(f"encodings of {len(cache_indices)} selection and held-out images loaded from {save_to}")
            return saved["semantic"], saved["noise"]
    log.info(f"encoding {len(cache_indices)} selection and held-out images ({method.encode_steps} steps)")
    started = time.perf_counter()
    semantic, noise = [], []
    for chunk in tqdm([cache_indices[i:i + method.render_batch_size]
                       for i in range(0, len(cache_indices), method.render_batch_size)], desc="encode", unit="batch"):
        s, n = method.encode(load_images(ctx, chunk, device))
        semantic.append(s.cpu())
        noise.append(n.cpu())
    semantic, noise = torch.cat(semantic), torch.cat(noise)
    save_to.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cache_indices": cache_indices, "semantic": semantic, "noise": noise}, save_to)
    log.info(f"encoded in {minutes(started)}")
    return semantic, noise


# ---------------------------------------------------------------- search

def source_seed(seed: int, source: int) -> int:
    return seed * 1000 + source


def sample_shifts(n: int, dim: int, radius: float, device, generator: Optional[torch.Generator] = None):
    """Random directions with norms uniform in [0, radius] (upstream's `uniform_norm`)."""
    unit = F.normalize(torch.randn(n, dim, generator=generator), dim=1)
    return (unit * torch.rand(n, 1, generator=generator) * radius).to(device)


def search_directions(method: GCD, source: torch.Tensor, n_iterations: int, n_samples: int, radius: float,
                      save_to: Optional[Path] = None, source_cache_index: Optional[int] = None,
                      seed: int = 0) -> Tuple[torch.Tensor, ProxyMLP]:
    """((n_iterations, latent dim) unit direction after each iteration, last proxy).

    source: one image, shape (1, C, R, R). With `save_to`, everything is saved after each
    iteration, and a search found there is continued (each iteration has its own seed, so a
    continued search gives the same samples as an uninterrupted one).
    """
    semantic, noise = method.encode(source)
    dim = semantic.shape[1]
    shifts, logits, distances, directions, proxy_state = [], [], [], [], None
    if save_to is not None and save_to.exists():
        saved = torch.load(save_to, map_location=source.device, weights_only=True)
        if saved["source_cache_index"] != source_cache_index or saved["n_samples"] != n_samples:
            raise ValueError(f"{save_to} is a search of another source or sample size; delete it to start over")
        shifts, logits, distances = [saved["shifts"]], [saved["logits"]], [saved["lpips"]]
        directions, proxy_state = list(saved["directions"]), saved["proxy"]
        log.info(f"resumed from {save_to}: {len(directions)} of {n_iterations} iterations already done")

    for iteration in range(len(directions), n_iterations):
        started = time.perf_counter()
        generator = torch.Generator().manual_seed(seed * 1000 + iteration)
        new_shifts = sample_shifts(n_samples, dim, radius, source.device, generator)
        for chunk in tqdm(new_shifts.split(method.render_batch_size), desc=f"iteration {iteration}", unit="batch"):
            chunk_logits, chunk_distances = method.score(method.render(noise[0], semantic + chunk), source[0])
            shifts.append(chunk)
            logits.append(chunk_logits)
            distances.append(chunk_distances)
        all_shifts, all_logits, all_distances = torch.cat(shifts), torch.cat(logits), torch.cat(distances)
        shifts, logits, distances = [all_shifts], [all_logits], [all_distances]

        torch.manual_seed(seed * 1000 + iteration)
        proxy = train_proxy(all_shifts, all_logits, all_distances)
        proxy_state = proxy.state_dict()
        directions.append(proxy_direction(proxy, dim, method.lpips_weight))
        cosine = f", cosine with the previous direction {float(directions[-1] @ directions[-2]):.3f}" \
            if len(directions) > 1 else ""
        log.info(f"iteration {iteration + 1} of {n_iterations}: {int((all_logits[-n_samples:] < 0).sum())} of "
                 f"{n_samples} new samples flipped{cosine} ({minutes(started)})")
        if save_to is not None:
            save_to.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"shifts": all_shifts.cpu(), "logits": all_logits.cpu(), "lpips": all_distances.cpu(),
                        "directions": torch.stack(directions).cpu(), "proxy": proxy_state,
                        "source_cache_index": source_cache_index, "n_samples": n_samples}, save_to)

    proxy = ProxyMLP(dim).to(source.device)
    proxy.load_state_dict(proxy_state)
    return torch.stack(directions).to(source.device), proxy.eval()


def proxy_direction(proxy: ProxyMLP, latent_dim: int, lpips_weight: float) -> torch.Tensor:
    """g-direction: unit vector along which the proxy's counterfactual loss falls fastest at the source."""
    device = next(proxy.parameters()).device
    shift = torch.zeros(1, latent_dim, device=device, requires_grad=True)
    loss = counterfactual_loss(*proxy(shift), weight_lpips=lpips_weight).sum()
    gradient = torch.autograd.grad(loss, shift)[0][0]
    return -F.normalize(gradient, dim=0)


def h_directions(proxy: ProxyMLP, latent_dim: int, n: int, max_step: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """((n, latent dim) unit h-directions, their eigenvalues): eigenvectors of the Hessian of the
    proxy's logit at the source, by |eigenvalue|; each signed so that the proxy's logit at
    `max_step` along it is the lower of the two."""
    device = next(proxy.parameters()).device
    hessian = torch.autograd.functional.hessian(lambda shift: proxy(shift[None])[0][0],
                                                torch.zeros(latent_dim, device=device), vectorize=True)
    eigenvalues, eigenvectors = torch.linalg.eigh((hessian + hessian.T) / 2)
    order = eigenvalues.abs().argsort(descending=True)[:n]
    vectors = eigenvectors[:, order].T
    with torch.no_grad():
        plus, minus = proxy(max_step * vectors)[0], proxy(-max_step * vectors)[0]
    return torch.where((plus <= minus)[:, None], vectors, -vectors), eigenvalues[order]


# ---------------------------------------------------------------- selection

@torch.no_grad()
def flip_logits(method: GCD, semantic: torch.Tensor, noise: torch.Tensor, directions: torch.Tensor,
                steps: torch.Tensor) -> torch.Tensor:
    """(n_directions, n_steps) centered logits of one image rendered along each direction."""
    shifts = (steps[None, :, None] * directions[:, None, :]).reshape(-1, directions.shape[1])
    renders = method.render(noise, semantic + shifts)
    logits = torch.cat([method.classifier(chunk).view(-1) for chunk in renders.split(method.render_batch_size)])
    return logits.view(len(directions), len(steps))


def flip_rates(logits: torch.Tensor) -> torch.Tensor:
    """(n_candidates,) fraction of the rendered images that flip (logit < 0 at some step)."""
    rendered = ~logits[..., 0].isnan()
    flipped = (logits < 0).any(-1) & rendered
    return flipped.sum(0) / rendered.sum(0).clamp_min(1)


def mean_lowest_logit(logits: torch.Tensor) -> torch.Tensor:
    """(n_candidates,) mean over the rendered images of the lowest logit along the steps."""
    return torch.nanmean(logits.amin(-1), dim=0)


def ranking(logits: torch.Tensor, candidates: Sequence[int]) -> List[int]:
    """Candidates by flip rate (highest first), ties broken by the lower mean lowest logit."""
    rates, lowest = flip_rates(logits), mean_lowest_logit(logits)
    return sorted(candidates, key=lambda c: (-float(rates[c]), float(lowest[c])))


def run_selection(method: GCD, directions: torch.Tensor, is_g: torch.Tensor, semantic: torch.Tensor,
                  noise: torch.Tensor, steps: torch.Tensor, n_round1: int, n_keep_h: int,
                  save_to: Optional[Path] = None, names: Optional[Sequence[str]] = None
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """(centered logits (image, candidate, step), NaN where not rendered; candidates kept for round 2).

    Round 1 renders every candidate on the first `n_round1` images; round 2 renders every
    g-direction and the `n_keep_h` best h-directions of round 1 on the others. Saved after each image.
    """
    n_images = len(semantic)
    names = list(names) if names is not None else [str(c) for c in range(len(directions))]
    logits = torch.full((n_images, len(directions), len(steps)), float("nan"))
    if save_to is not None and save_to.exists():
        saved = torch.load(save_to, weights_only=True)
        if saved["logits"].shape == logits.shape and torch.allclose(saved["directions"], directions.cpu()):
            logits = saved["logits"]
            log.info(f"selection resumed from {save_to}: {int((~logits[:, :, 0].isnan()).sum())} "
                     f"(image, candidate) pairs already rendered")

    def report(round_name, images, candidates):
        rates = flip_rates(logits[images])
        ordered = ranking(logits[images], candidates)
        log.info(f"{round_name}, flip rates on {len(images)} images: "
                 + ", ".join(f"{names[c]} {float(rates[c]):.3f}" for c in ordered))

    def render_missing(images, candidates: torch.Tensor):
        for i in tqdm(images, desc="selection", unit="image"):
            missing = candidates & logits[i, :, 0].isnan()
            if not missing.any():
                continue
            logits[i, missing] = flip_logits(method, semantic[i].to(directions.device),
                                              noise[i].to(directions.device), directions[missing], steps).cpu()
            if save_to is not None:
                torch.save({"logits": logits, "directions": directions.cpu(), "steps": steps.cpu()}, save_to)

    round1 = range(min(n_round1, n_images))
    log.info(f"selection round 1: {len(directions)} candidates on {len(round1)} images, "
             f"{len(directions) * len(round1) * len(steps)} renders")
    started = time.perf_counter()
    render_missing(round1, torch.ones(len(directions), dtype=torch.bool))
    report(f"round 1 done in {minutes(started)}", round1, list(range(len(directions))))

    h_candidates = (~is_g).nonzero().flatten().tolist()
    kept = is_g.clone()
    kept[ranking(logits[:n_round1], h_candidates)[:n_keep_h]] = True
    round2 = range(n_round1, n_images)
    log.info(f"selection round 2: kept {[names[c] for c in kept.nonzero().flatten()]} on {len(round2)} more "
             f"images, {int(kept.sum()) * len(round2) * len(steps)} renders")
    started = time.perf_counter()
    render_missing(round2, kept)
    report(f"round 2 done in {minutes(started)}", range(n_images), kept.nonzero().flatten().tolist())
    return logits, kept


def choose_direction(logits: torch.Tensor, kept: torch.Tensor) -> int:
    """The kept candidate with the highest flip rate on all selection images."""
    return ranking(logits, kept.nonzero().flatten().tolist())[0]


def summarize(args, method, sources, selection, heldout, names, eigenvalues, directions, is_g, logits, kept,
              chosen, heldout_logits, successive_cosines) -> dict:
    rates, rates_round1 = flip_rates(logits), flip_rates(logits[:args.n_round1])
    lowest = mean_lowest_logit(logits)
    unit = F.normalize(directions.float(), dim=1).cpu()
    g = is_g.nonzero().flatten()
    steps = torch.tensor(args.flip_steps)
    heldout_flipped = (heldout_logits[:, 0] < 0)
    first_flip = [float(steps[row.nonzero()[0]]) for row in heldout_flipped if row.any()]
    return {
        "settings": vars(args), "method_config": method.config(),
        "images": {"sources": sources, "selection": selection, "heldout": heldout},
        "candidates": [{
            "name": name, "eigenvalue": eigenvalues[c],
            "flip_rate_round1": round(float(rates_round1[c]), 4),
            "flip_rate_selection": round(float(rates[c]), 4) if kept[c] else None,
            "mean_lowest_logit": round(float(lowest[c]), 4), "cosine_with_chosen": round(float(unit[c] @ unit[chosen]), 3),
            # an h-direction close to its own g-direction (|cosine| near 1) adds nothing new
            "cosine_with_own_g": round(float(unit[c] @ unit[names.index(name.split("_")[0] + "_g")]), 3),
        } for c, name in enumerate(names)],
        "source_sensitivity": {
            "g_flip_rates": [round(float(rates[c]), 4) for c in g],
            "g_cosines": [[round(float(unit[a] @ unit[b]), 3) for b in g] for a in g],
            "cosine_with_previous_iteration": successive_cosines,
        },
        "chosen": {"name": names[chosen], "flip_rate_selection": round(float(rates[chosen]), 4)},
        "heldout": {"flip_rate": round(float(heldout_flipped.any(-1).float().mean()), 4),
                    "mean_first_flip_step": round(sum(first_flip) / len(first_flip), 3) if first_flip else None},
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-sources", type=int, default=5, help="source images (paper's ablation: 5)")
    ap.add_argument("--n-iterations", type=int, default=8)
    ap.add_argument("--n-samples", type=int, default=1024, help="rendered images per iteration")
    ap.add_argument("--radius", type=float, default=4.0, help="largest latent shift (paper's ablation: 4 is best)")
    ap.add_argument("--n-h", type=int, default=3, help="h-directions per source (paper's ablation: top 3)")
    ap.add_argument("--n-selection", type=int, default=128, help="selection images (paper's ablations: 128)")
    ap.add_argument("--n-round1", type=int, default=32, help="selection images that see every candidate")
    ap.add_argument("--n-keep-h", type=int, default=5, help="h-directions kept for round 2")
    ap.add_argument("--n-heldout", type=int, default=64, help="images of the held-out check")
    ap.add_argument("--flip-steps", type=float, nargs="+", default=[0.75, 1.5, 2.25, 3.0],
                    help="step sizes of the flip test, the last being the largest")
    ap.add_argument("--encode-steps", type=int, default=250)
    ap.add_argument("--render-steps", type=int, default=20)
    ap.add_argument("--render-batch-size", type=int, default=64)
    ap.add_argument("--outputs-root", default="outputs")
    ap.add_argument("--data-root", default=None, help="default: $ROBUST_GCF_DATA or ./data")
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args(argv)


if __name__ == "__main__":
    main()
