# DiME: Diffusion Models for Counterfactual Explanations

Counterfactuals by classifier-guided diffusion (Jeanneret, Simon and Jurie, ACCV 2022), from
[github.com/guillaumejs2403/DiME](https://github.com/guillaumejs2403/DiME), commit
`3267bbfb383dc8cfe6760d77b61d9d154b03c46b`. CelebA with DiME's released DDPM; ChestMNIST with a
DDPM of the same architecture that we train (`train_ddpm.py`), as DiME provides none.

## Files

| file | origin |
|---|---|
| `core/` | DiME's `core/`, vendored unchanged (MIT; see `LICENSE` and `core/LICENSE`, OpenAI's guided-diffusion) |
| `wrapper.py` | **ours**: the `CFMethod`, a port of the CF loop in DiME's `main.py` |
| `ddpm.py` | **ours**: DiME's UNet and diffusion for any number of image channels |
| `train_ddpm.py` | **ours**: trains that DDPM on a cache (ChestMNIST) |

Only the files the CF loop needs were copied:
- `__init__`, `gaussian_diffusion`, `respace`, `unet`, `nn`, `fp16_util`, `logger`, `losses`, `script_util`, `sample_utils`.

Not copied:
- `dist_util` (MPI);
- the dataset, training and evaluation scripts;
- DiME's CelebA classifier, oracle and VGGFace2 (FVA) models. M0 is the classifier here.

## Setup

Download `ddpm-celeba.pt` from [huggingface.co/guillaumejs2403/DiME](https://huggingface.co/guillaumejs2403/DiME)
and save it as `outputs/dime/celeba_smiling/m0/ddpm.pt`: every task's DDPM is read from
`outputs/dime/{task}/{variant}/ddpm.pt`, whether released or trained by us. Its architecture is
DiME's `MODEL_FLAGS`:
- 128 px, 128 channels, attention at resolutions 32, 16 and 8, 4 heads;
- 500 diffusion steps, respaced to 200 for sampling.

The perceptual loss uses torchvision's ImageNet VGG-19, which downloads on first use (about 550 MB).

DiME's CelebA preprocessing (resize, then center crop to 128) is our `center` crop, so the
task caches feed it directly.

### Training a DDPM for ChestMNIST

DiME releases no ChestMNIST model, so `train_ddpm.py` (ours) trains one. It uses:
- DiME's architecture with as many input channels as the cache (1 for ChestMNIST), so
  `build_ddpm(3)` loads DiME's `ddpm-celeba.pt` strictly;
- guided-diffusion's training recipe: uniform timesteps, the hybrid loss, AdamW lr 1e-4 and EMA 0.9999;
- every train image of the task's cache, with no augmentation; or, with `--balanced`, the task's
  labelled train images drawn class-balanced by its label (as COIN's `--balanced`). Effusion is 17.9%
  of the 51,666 labelled ChestMNIST train images; the natural setting uses all 78,468 cache train images.

```
python -m cf_methods.dime.train_ddpm --task chestmnist_effusion --max-steps 100000 --bf16 --balanced
python -m cf_methods.dime.train_ddpm --task chestmnist_effusion --max-steps 200000 --bf16 --balanced --resume
```

Run files are written to `outputs/dime/chestmnist/`:
- `checkpoint.pt`, `metrics.csv` and `train.log`;
- EMA samples in `samples/`.

The weights DiME uses are stored per task and classifier variant, as for COIN and HVAE, in
`outputs/dime/chestmnist_effusion/m0/`:
- `ddpm.pt`: the EMA weights, written when the run reaches `--max-steps`;
- `config.json`: which weights (`ema` or `model`), the step, and the run they come from.

To use a run stopped earlier, export the weights of its `checkpoint.pt` there:

```
python -m cf_methods.dime.train_ddpm --task chestmnist_effusion --export ema     # or: --export model
python -m cf_methods.dime.train_ddpm --task chestmnist_effusion --export ema --overwrite  # replace them
```

Early in training, prefer `model`: the EMA (rate 0.9999) still holds 13.5% of the random
initialization after 20,000 steps and 5% after 30,000.

The wrapper reads them from there. It takes the UNet's channels from the checkpoint, so
ChestMNIST CFs are 1-channel like the cache and M0's input. The VGG-19 perceptual loss gets the gray
image through DiME's `Normalizer`, whose 3-channel ImageNet mean broadcasts it to 3 channels, the
same as repeating it. DiME's CF settings (`start_step`, `classifier_scales`, the loss weights) were
tuned for CelebA and are not yet checked on ChestMNIST.

## Generate

```
python scripts/generate_cfs.py --method dime --task celeba_smiling
python scripts/generate_cfs.py --method dime --task celeba_smiling --method-config start_step=40 classifier_scales=[8,10]
python scripts/generate_cfs.py --method dime --task chestmnist_effusion      # after train_ddpm.py
```

| setting | default (DiME's README) | meaning |
|---|---|---|
| `start_step` | 60 | tau: how far into the 200-step respaced chain the image is noised |
| `classifier_scales` | [8, 10, 15] | guidance scales, tried in order on the images not yet flipped |
| `l1_loss` | 0.05 | L1 distance between the noisy image z_t and the input |
| `perceptual_weight`, `perceptual_layer` | 30, 18 | VGG-19 feature distance (first 18 layers) |
| `use_logits` | true | guide with the logit instead of the log-probability |
| `timestep_respacing` | 200 | sampling steps of the 500-step chain |
| `use_sampling_on_x_t` | true | sample, not take the mean, in the inner denoising |

Extras per image:
- `found`: M0 calls the CF negative;
- `classifier_scale`: the first scale that flipped it, or null.

### Differences from DiME's `main.py`

- **Classifier.** M0, with its decision threshold moved to logit 0, instead of DiME's DenseNet.
  As in DiME it takes [-1, 1] images and returns one logit.
- **Target.** Always the negative class, not `1 - prediction`. The evaluation images are ones
  M0 calls positive, so this is the same for them.
- **Precision.** fp16 only on CUDA.

### Cost

At every one of the `start_step` guided steps, DiME denoises the current image all the way down
to get a clean estimate. One scale therefore costs about tau² / 2 UNet passes: about 1,800 at tau = 60.
Each further scale costs the same again for the images still unflipped. This needs a GPU.
Lowering `start_step` cuts the cost roughly quadratically, but makes smaller changes.
