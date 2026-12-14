# COIN: counterfactual inpainting

Counterfactuals from COIN (Shvetsov et al., *COIN: Counterfactual inpainting for weakly supervised
semantic segmentation for medical images*,
[github.com/Dmytro-Shvetsov/counterfactual-search](https://github.com/Dmytro-Shvetsov/counterfactual-search)).
A GAN is trained once per classifier. Its explainer `I_f(x, c)` either inpaints what makes M0 call
the image positive (c = 1) or keeps the image (c = 0). A counterfactual is one pass with c = 1:
no optimization at generation time and no randomness.

## Files

| file | origin |
|---|---|
| `model.py` | **ours**: re-implementation of upstream's v2 networks (`src/models/cgan`), save / load |
| `train.py` | **ours**: Lightning training with upstream's v2 recipe (`counterfactual_inpainting_cgan_v2.py`) |
| `wrapper.py` | the `CFMethod` |

The upstream repository has no licence file, so nothing is vendored.

## Train (one COIN per task and classifier variant)

```
python -m cf_methods.coin.train --task chestmnist_effusion
```

This writes to `outputs/coin/{task}/{variant}/`:
- `model.pt` and `config.json` (the explainer; the discriminator only lives in the checkpoint);
- `samples/epochNNN.png`, with rows for inputs, CFs and |x − x_cf|;
- `lightning/last.ckpt`, to continue with `--resume`;
- `logs/metrics.csv`.

The recipe follows upstream's `configs/counterfactual/cf_inpainting_v2.yaml`:
- Adam with lr 2e-4 and betas (0, 0.999), batch 16, fp32, no augmentation.
- The generator is updated every 5th batch, the discriminator every batch.
- The generator's loss: adversarial (BCE) + 5 · KL to the desired probability + 1 · L1 reconstruction with the cyclic term + 0.05 · TV of the change map.
- The architecture is in `model.DEFAULT_SETTINGS`; change it with `--model KEY=VALUE ...`.

By default the train images come in their natural class balance, as for every generator we
train. `--balanced` instead draws them class-balanced by the task's label, with the classifiers'
seeded sampler. It is meant for imbalanced tasks such as chestmnist_effusion: the explainer only
learns to inpaint (c = 1) from images M0 calls positive, and those are rare there. The choice is
recorded in `config.json` (`training.balanced`).

Upstream trains 151 epochs on CT slices. Our default of 20 epochs is a placeholder: choose it per
task from the validation curves.

`val/cf_success` is the share of M0-positive validation images whose CF M0 calls negative.
`val/cf_l1` is how much those CFs change, and `val/identity_l1` how well c = 0 keeps an image.

The default explainer has 53.1 M parameters and the discriminator 38.4 M (at 3 channels). Train
on a GPU.

### Differences from upstream

- **Resolution.** Upstream works at 256 px. Our caches are 128 px, so the bottleneck is 4 × 4
  instead of 8 × 8.
- **Channels.** The output has as many channels as the image (upstream: always 1). CelebA is RGB.
- **Classes.** The condition is M0's centered p(positive), binned at 0.5
  (`ctx.method_classifier("-11")`), so c = 1 exactly when M0 calls the image positive.
- **Spectral norm.** torch's `spectral_norm` instead of upstream's `SNConv2d`. Upstream also
  updates the power iteration in eval mode, so its CFs depend on how many images it explained
  before. Ours are fixed once trained.
- **Adversarial loss.** Upstream's config says `adv_loss: mse`, but its code only checks that the
  option is set, so it trains with BCE-with-logits. We keep BCE.
- **Generator schedule.** Every 5th batch counts batches since the start of this run, so it
  restarts after `--resume`.

## Generate

```
python scripts/generate_cfs.py --method coin --task chestmnist_effusion
```

The method has no settings. `reconstruct` (for E1) is the same explainer with c = 0.
