"""Train an image VAE (the torch-vae architecture) for one dataset.

Examples (from the repository root, with .venv active):
    python scripts/train_autoencoder.py dataset=chestmnist                 # from scratch, 128 px
    python scripts/train_autoencoder.py autoencoder=torch_vae_pretrained epochs=0
                                                  # import torch-vae's CelebA weights (64 px)
    python scripts/train_autoencoder.py autoencoder=torch_vae_pretrained epochs=5
                                                  # fine-tune them on our center-cropped cache

    # quick smoke run
    python scripts/train_autoencoder.py dataset=chestmnist epochs=1 train.limit_train_batches=20 \
        train.limit_val_batches=5 train.overwrite=true

Output: outputs/autoencoders/{dataset}/{name}/ (see robust_gcf/training/train_autoencoder.py).
Check the reconstructions with: python -m robust_gcf.evaluation.evaluate_autoencoder --help
"""
import hydra
from omegaconf import DictConfig

from robust_gcf.training.train_autoencoder import train


@hydra.main(config_path="../configs", config_name="autoencoder", version_base="1.3")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
