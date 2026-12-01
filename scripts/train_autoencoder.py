"""Train an image VAE (diffusers AutoencoderKL) for one dataset.

Examples (from the repository root, with .venv active):
    python scripts/train_autoencoder.py                                    # celeba, kl_f8
    python scripts/train_autoencoder.py dataset=chestmnist
    python scripts/train_autoencoder.py autoencoder=kl_f16                # coarser latent
    python scripts/train_autoencoder.py autoencoder.pretrained=stabilityai/sd-vae-ft-mse \
        autoencoder.name=kl_f8_sd epochs=3                                 # fine-tune the SD VAE

    # quick smoke run
    python scripts/train_autoencoder.py epochs=1 train.limit_train_batches=20 \
        train.limit_val_batches=5 train.disc_start=10 train.overwrite=true

Output: outputs/autoencoders/{dataset}/{name}/ (see robust_gcf/training/train_autoencoder.py).
"""
import hydra
from omegaconf import DictConfig

from robust_gcf.training.train_autoencoder import train


@hydra.main(config_path="../configs", config_name="autoencoder", version_base="1.3")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
