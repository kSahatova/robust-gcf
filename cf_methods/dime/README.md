# DiME: Diffusion Models for Counterfactual Explanations

Counterfactuals by classifier-guided diffusion (Jeanneret, Simon and Jurie, ACCV 2022), from
[github.com/guillaumejs2403/DiME](https://github.com/guillaumejs2403/DiME), commit
`3267bbfb383dc8cfe6760d77b61d9d154b03c46b`. CelebA only: DiME provides no diffusion model for
ChestMNIST.

## Files

| file | origin |
|---|---|
| `core/` | DiME's `core/`, vendored unchanged (MIT; see `LICENSE` and `core/LICENSE`, OpenAI's guided-diffusion) |
| `wrapper.py` | **ours**: the `CFMethod`, a port of the CF loop in DiME's `main.py` |

Only the files the CF loop needs were copied:
- `__init__`, `gaussian_diffusion`, `respace`, `unet`, `nn`, `fp16_util`, `logger`, `losses`, `script_util`, `sample_utils`.

Not copied:
- `dist_util` (MPI);
- the dataset, training and evaluation scripts;
- DiME's CelebA classifier, oracle and VGGFace2 (FVA) models. M0 is the classifier here.

## Setup

Download `ddpm-celeba.pt` from [huggingface.co/guillaumejs2403/DiME](https://huggingface.co/guillaumejs2403/DiME)
to `{data_root}/pretrained/dime/ddpm-celeba.pt`. Its architecture is DiME's `MODEL_FLAGS`:
- 128 px, 128 channels, attention at resolutions 32, 16 and 8, 4 heads;
- 500 diffusion steps, respaced to 200 for sampling.

The perceptual loss uses torchvision's ImageNet VGG-19, which downloads on first use (about 550 MB).

DiME's CelebA preprocessing (resize, then center crop to 128) is our `center` crop, so the
task caches feed it directly.

## Generate

```
python scripts/generate_cfs.py --method dime --task celeba_smiling
python scripts/generate_cfs.py --method dime --task celeba_smiling --method-config start_step=40 classifier_scales=[8,10]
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
