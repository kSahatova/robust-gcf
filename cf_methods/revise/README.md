# REVISE (Joshi et al., 2019)

Gradient descent on each image's VAE latent until M0 predicts the negative class, keeping the
valid iterate with the lowest `BCE + distance_weight * mean |x_cf - x|`. Our re-implementation
of the CARLA REVISE class, adapted to this pipeline (changes listed in `wrapper.py`).

| File | Origin |
|---|---|
| `wrapper.py` | Ours: REVISE as a `CFMethod`, all images of a batch optimized together. |

## Needs

The dataset's VAE in `outputs/autoencoders/{dataset}/{name}/`: the convolutional VAE of
[torch-vae](https://github.com/menzHSE/torch-vae) (M. Enzweiler), re-implemented in
`robust_gcf.models.autoencoder` with the same layer names so its published weights load.
REVISE works at the VAE's resolution; the runner scales the CFs back to the evaluation set's.

- **CelebA**: torch-vae's weights (64 px, 64 latent dims, trained on its CelebA train split
  resized to 64 x 64 without cropping). The repository has no licence file.

  ```
  mkdir -p outputs/autoencoders/celeba
  curl -L -o outputs/autoencoders/celeba/vae_filters_0128_dims_0064.pth \
      https://raw.githubusercontent.com/menzHSE/torch-vae/main/models/celeb-a/vae_filters_0128_dims_0064.pth
  python scripts/train_autoencoder.py autoencoder=torch_vae_pretrained epochs=0   # import as is
  ```

  Our cache is center-cropped, theirs was squashed: `epochs=5` instead of `epochs=0` fine-tunes
  the weights on our cache. Needs a 64 px cache with M0's crop (built on first use).
- **ChestMNIST**: no published weights; train at M0's 128 px:

  ```
  python scripts/train_autoencoder.py dataset=chestmnist
  ```

Check the reconstructions before generating CFs (`--task` adds M0's agreement on them):

```
python -m robust_gcf.evaluation.evaluate_autoencoder --dataset celeba --name torch_vae_pretrained \
    --images evalset --task celeba_smiling
```

## Use

From the repository root:

```
python scripts/generate_cfs.py --method revise --task celeba_smiling --max-images 8 \
    --method-config distance_weight=1.0     # the dataset's only VAE; else add autoencoder=NAME
python scripts/evaluate_cfs.py --task celeba_smiling --methods revise
```

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `autoencoder` | the only one | VAE in `outputs/autoencoders/{dataset}/` (`torch_vae`: trained by us; `torch_vae_pretrained`: torch-vae's CelebA weights); required when there are several |
| `distance_weight` | 1.0 | REVISE's lambda, per pixel (not tuned yet) |
| `target_confidence` | 0.5 | an iterate is valid when the centered p(negative) reaches this |
| `distance_to` | `input` | `input` (x) or `reconstruction` (G(E(x))) |
| `optimizer`, `lr`, `max_iter` | `adam`, 0.5, 1000 | as in the earlier CARLA-based class |

`target_confidence` only filters iterates; the loss does not push beyond the point where the
classification and distance terms balance. A higher confidence therefore needs a smaller
`distance_weight`, otherwise no iterate is valid (`found` is False in the extras).
