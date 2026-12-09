"""GCD as a `CFMethod`: move each image's semantic latent along one fixed, global direction.

Per image: encode, render the image at a grid of step sizes along the direction, return the one
with the lowest counterfactual loss (paper, Eq. 5 and Algorithm 3).

Resolution: factuals, CFs, the classifier and LPIPS are at 128 px. The DiffAE runs at its own
resolution (CelebA 128, CheXpert 224): `encode` resizes up to it, `render` resizes back.

Needs two files:
    {outputs_root}/gcd/{weights}.safetensors                    see `weights_path` and README.md
    {outputs_root}/gcd/{target}/{variant}/direction.pt         see `direction_path`
"""
from __future__ import annotations

from pathlib import Path

import lpips
import torch
import torch.nn.functional as F

from cf_methods.gcd.autoencoder import AUTOENCODERS, ENCODE_STEPS, RENDER_STEPS, load_autoencoder
from cf_methods.gcd.losses import counterfactual_loss
from robust_gcf.cf.base import CFMethod
from robust_gcf.core.task import TaskContext

def build_method(**settings) -> "GCD":
    return GCD(**settings)


def weights_path(ctx: TaskContext) -> Path:
    """The DiffAE weights, converted by convert_checkpoint.py; shared by all targets of the dataset."""
    if ctx.dataset not in AUTOENCODERS:
        raise NotImplementedError(f"GCD has no diffusion autoencoder for {ctx.dataset}")
    return ctx.outputs_root / "gcd" / AUTOENCODERS[ctx.dataset][0]


def resize(x: torch.Tensor, size: int) -> torch.Tensor:
    """[-1, 1] images to `size` px (bicubic; antialiased when shrinking)."""
    if x.shape[-1] == size:
        return x
    shrink = size < x.shape[-1]
    return F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False, antialias=shrink).clamp(-1, 1)


def direction_path(ctx: TaskContext) -> Path:
    """A (512,) or (1, 512) tensor; stepping along +direction lowers the classifier's logit."""
    return ctx.outputs_root / "gcd" / ctx.name / ctx.variant / "direction.pt"


class GCD(CFMethod):
    name = "gcd"
    value_range = "-11"
    resolution = 128

    def __init__(self, n_step_sizes: int = 128, max_step_size: float = 3.0, lpips_weight: float = 1.0,
                 encode_steps: int = ENCODE_STEPS, render_steps: int = RENDER_STEPS,
                 render_batch_size: int = 64):
        self.n_step_sizes, self.max_step_size = n_step_sizes, max_step_size
        self.lpips_weight = lpips_weight
        self.encode_steps, self.render_steps = encode_steps, render_steps
        self.render_batch_size = render_batch_size

    def setup(self, ctx, classifier, device) -> None:
        self.load_models(ctx, classifier, device)
        direction = torch.load(direction_path(ctx), map_location=device, weights_only=True)
        self.direction = F.normalize(direction.flatten().float(), dim=0)

    def load_models(self, ctx, classifier, device) -> None:
        """Everything except the direction (find_direction.py starts from here)."""
        super().setup(ctx, classifier, device)
        weights = weights_path(ctx)
        if not weights.exists():
            raise FileNotFoundError(f"{weights} does not exist; download and convert the DiffAE checkpoint (cf_methods/gcd/README.md)")
        self._autoencoder = load_autoencoder(weights, device, AUTOENCODERS[ctx.dataset][1])
        self._lpips = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()

    def generate_batch(self, x):
        results = [self.explain(*image, self.direction) for image in zip(x, *self.encode(x))]
        return torch.stack([cf for cf, _ in results]), [extras for _, extras in results]

    @torch.no_grad()
    def encode(self, x):
        """(semantic latents, noise) of a batch of images; the noise is at the DiffAE's resolution."""
        x = resize(x, self._autoencoder.image_size)
        semantic = self._autoencoder.encode(x)
        return semantic, self._autoencoder.invert(x, semantic, self.encode_steps)

    def explain(self, factual, semantic, noise, direction):
        """(CF, extras) for one image: line search along `direction`, starting at step 0."""
        step_sizes = torch.linspace(0, self.max_step_size, self.n_step_sizes, device=factual.device)
        candidates = self.render(noise, semantic + step_sizes[:, None] * direction)
        logits, distances = self.score(candidates, factual)

        best = counterfactual_loss(logits, distances, weight_lpips=self.lpips_weight).argmin().item()
        flipped = (logits < 0).nonzero().flatten()  # the classifier's threshold is at logit 0
        return candidates[best], {
            "step_size": step_sizes[best].item(), "logit": logits[best].item(), "lpips": distances[best].item(),
            # step 0 is the plain reconstruction: its logit shows what the autoencoder alone changes
            "logit_reconstruction": logits[0].item(), "lpips_reconstruction": distances[0].item(),
            "smallest_flip_step": step_sizes[flipped[0]].item() if len(flipped) else None}

    @torch.no_grad()
    def render(self, noise, semantics):
        """One image per semantic latent, all from the same noise, at the method's resolution."""
        return torch.cat([
            resize(self._autoencoder.render(noise.expand(len(chunk), *noise.shape), chunk, self.render_steps),
                   self.resolution)
            for chunk in semantics.split(self.render_batch_size)])

    @torch.no_grad()
    def score(self, images, factual):
        """(centered logit, LPIPS to the factual), each of shape (N,)."""
        logits, distances = [], []
        for chunk in images.split(self.render_batch_size):
            logits.append(self.classifier(chunk))
            distances.append(self._lpips(chunk, factual.expand_as(chunk)).flatten())
        return torch.cat(logits), torch.cat(distances)
