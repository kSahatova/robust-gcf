# GCD (Global Counterfactual Directions, Sobieski & Biecek, ECCV 2024)

CelebA, and ChestMNIST through the authors' CheXpert DiffAE (224 px, grayscale; images are
resized from 128 to 224 px for the DiffAE and back).

| File | Origin |
|---|---|
| `diffae/` | Copied unchanged from [sobieskibj/gcd](https://github.com/sobieskibj/gcd), commit `d540f77e59f8d1e46dfc743403e247e99f9d7882`, `gcd/src/dae/default/` (network files only). That code is itself ported from [DiffAE](https://github.com/phizaz/diffae). The GCD repository has no licence file. |
| `autoencoder.py` | Ours: DDIM encode / invert / render, replacing upstream's diffusion classes. |
| `proxy.py`, `losses.py` | Ours, following upstream's proxy MLP and losses (single logit instead of 40 classes; ordinary early stopping, see `train_proxy`). |
| `wrapper.py` | Ours: GCD as a `CFMethod` (line search along a fixed direction, paper's Algorithm 3). Reads `outputs/gcd/{target}/{variant}/direction.pt`. |
| `find_direction.py` | Ours: writes that file, following the paper's Algorithms 1 and 2. |
| `convert_checkpoint.py` | Ours: EMA weights of the Lightning checkpoint to safetensors. |

## Weights

`celeba128_autoenc.ckpt` from the authors' [Drive folder](https://drive.google.com/drive/folders/1-HraJKbEI8wNIKWh5YS3RzVyAYmP9-Yd) (`weights/dae/celeba/`). Converting and loading need `safetensors` (`pip install -e ".[ae]"`). From the repository root:

```
mkdir -p outputs/gcd
curl -L -o outputs/gcd/celeba128_autoenc.ckpt "https://drive.usercontent.google.com/download?id=1U_oXNMe0Cju-uBWgI4caGYeAMjHJQZxr&export=download&confirm=t"
python cf_methods/gcd/convert_checkpoint.py outputs/gcd/celeba128_autoenc.ckpt
```

For ChestMNIST, convert the authors' CheXpert DiffAE the same way
(`python cf_methods/gcd/convert_checkpoint.py outputs/gcd/chexpert224_autoenc.ckpt`). It is grayscale and
224 px; its network config (`chexpert224_config` in `autoencoder.py`) was read off the checkpoint's
tensor shapes and loads strictly. The wrapper resizes the 128 px factuals to 224 px for the DiffAE
and its renders back to 128 px, so M0, LPIPS and the stored CFs stay at 128 px.

## Use

From the repository root, once per task:

```
python -m cf_methods.gcd.find_direction --task celeba_smiling
python scripts/generate_cfs.py --method gcd --task celeba_smiling --max-images 8     --method-config render_steps=20 n_step_sizes=32
python scripts/evaluate_cfs.py --task celeba_smiling --methods gcd
```

`find_direction` runs the 5-source protocol (details in its docstring): a search per source image
from the validation split, its g-direction and top 3 h-directions as candidates, a two-round
selection by flip rate on 128 other validation images, and a held-out check of the frozen direction
on 64 more. `direction.json` keeps every candidate's flip rate and the agreement between the
sources' g-directions (`source_sensitivity`). Each stage is saved as it is computed, so rerunning
the same command resumes an interrupted run. Estimated cost on a T4 at 20 render steps: about
13 h per CelebA task and 34 h for ChestMNIST, mostly the 5 searches.

The paper's line search picks the step with the lowest `logit + LPIPS`. With M0's logits, that is
usually near the largest step (3), well past the first flip. Each image's `smallest_flip_step` is
stored in the extras of `meta.parquet`, so the minimal counterfactual can be measured too.
