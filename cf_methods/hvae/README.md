# HVAE: VAEX, a classifier-conditioned hierarchical VAE

Counterfactuals from VAEX ([github.com/nverchev/VAEX](https://github.com/nverchev/VAEX),
commit `6ca37c41e35f96d8f3769f9be2f0d22bcafcf465`). The VAE is trained once per classifier and
conditioned on that classifier's probability for each image. A counterfactual is one pass:
- encode the image under the target condition;
- set the top latent's conditioned channel to the target;
- decode.

No optimization runs at generation time.

## Files

| file | origin |
|---|---|
| `vaex/` | upstream model code, vendored (GPL-3.0, see `vaex/LICENSE`) |
| `vaex/config/experiment.py` | **ours**: stand-in for upstream's drytorch/Hydra experiment |
| `model.py` | build / save / load, 128 ↔ 129 px resizing, M0's log-probabilities |
| `losses.py` | upstream's loss (`src/lib/objectives.py`) ported without drytorch |
| `train.py` | Lightning training with upstream's recipe |
| `wrapper.py` | the `CFMethod` |

Vendored files and their upstream paths:
- `vaex/module/{autoencoders,layers}.py` ← `src/module/`
- `vaex/config/{options,torch}.py` ← `src/config/`
- `vaex/data/structures.py` ← `src/data/`

They are unchanged except for these patches, which let them run on Python 3.11 without drytorch:
- `src.…` imports → package-relative imports.
- `from typing import override` → `from typing_extensions import override` (`override` is Python 3.12+).
- PEP 695 aliases (`type NormFactory = …`, `type ActClass = …`, `type NormClass = …`) → plain assignments (3.12+).

`cf_methods/hvae` as a whole derives from GPL-3.0 code: keep `vaex/LICENSE` with it.

## Train (one HVAE per task and classifier variant)

```
python -m cf_methods.hvae.train --task celeba_smiling
```

This writes to `outputs/hvae/{task}/{variant}/`:
- `model.pt` and `config.json`;
- `samples/epochNNN.png`, with rows for inputs, reconstructions and CFs;
- `lightning/last.ckpt`, to continue with `--resume`;
- `logs/metrics.csv`.

The recipe follows upstream:
- Adam with lr 1e-3, 50 epochs, batch 32, no augmentation.
- The lr is multiplied by 0.5987 after epochs 10, 20, 30 and 40.
- Loss: `NLL + 100 * KLD_FB`, with free bits 1 and a running pixel variance (momentum 0.9).
- The architecture is in `model.DEFAULT_SETTINGS`; change it with `--model KEY=VALUE ...`.

By default the train images come in their natural class balance, as for every generator we
train. `--balanced` instead draws them class-balanced by the task's label, with the classifiers'
seeded sampler. It is meant for imbalanced tasks: on celeba_young (78% positive), M0 gives
strong "not young" conditions to only 7% of the images, and the HVAE trained on the natural
distribution barely flips M0. The choice is recorded in `config.json` (`training.balanced`).

`val/cf_success_r{r}` tracks, for each relaxation r in `--val-relaxations` (default 1.0, 0.8,
0.6, 0.4), the share of M0-positive validation images whose CF M0 calls negative. Relaxation is
chosen at generation time, so these curves show which r to generate with. Expect r = 1.0 to stay
low: it keeps the most of the image, the attribute included.

The default model has 10.1 M parameters at 129 px. Train it on a GPU.

### Differences from upstream

- **Resolution.** VAEX needs a size of 2^k + 1: each transposed convolution maps n → 2n − 1.
  Upstream center-crops CelebA to 148 and resizes to 129. Here the task's 128 px cache is
  upsampled bicubically to 129 inside the model, and CFs are resized back to 128. M0 always sees
  128 px images.
- **Classes.** They are the task's [negative, positive], not upstream's [Female, Male].
  The condition is M0's centered p(negative), and CFs target class 0 (negative).
- **Classifier.** M0 with its decision threshold moved to logit 0
  (`ctx.method_classifier("01", two_class=True)`), so p = 0.5 is M0's own threshold.

## Generate

```
python scripts/generate_cfs.py --method hvae --task celeba_smiling --method-config relaxation=0.8
```

`relaxation` (default 1.0) weighs the posterior of the lower latents:
- 1 keeps the most of the image;
- 0 decodes from the priors only.

Upstream reports 1.0, 0.8, 0.6, 0.4 and 0.2. The latents are sampled with the standard deviation
divided by 3, so the CFs depend on the seed of `generate_cfs`.
