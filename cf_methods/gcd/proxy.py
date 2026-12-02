"""GCD's proxy: an MLP that predicts, from a semantic latent, the classifier's logit and the LPIPS
distance to the source image. Its gradient gives a direction without gradients of the classifier.
"""
from __future__ import annotations

import copy

import torch
from torch import nn

from cf_methods.gcd.losses import proxy_loss


class ProxyMLP(nn.Module):
    def __init__(self, latent_dim: int = 512, hidden_dims=(256, 128, 64)):
        super().__init__()
        layers, in_dim = [], latent_dim
        for hidden_dim in hidden_dims:
            layers += [nn.Linear(in_dim, hidden_dim), nn.Sigmoid()]
            in_dim = hidden_dim
        self.layers = nn.Sequential(*layers, nn.Linear(in_dim, 2))

    def forward(self, latent: torch.Tensor):
        """(logit, lpips), each of shape (B,); lpips is in [0, 1]."""
        output = self.layers(latent)
        return output[:, 0], torch.sigmoid(output[:, 1])


def train_proxy(latents: torch.Tensor, logits: torch.Tensor, lpips: torch.Tensor, max_epochs: int = 1024,
                batch_size: int = 128, lr: float = 1e-3, val_fraction: float = 1 / 8,
                patience: int = 20) -> ProxyMLP:
    """Fit a new proxy; stop after `patience` epochs without a new best validation loss and keep
    the best weights.

    Upstream instead stops when the loss exceeds the mean of its last 5 values, which often
    happens on the initial plateau of this sigmoid MLP, before it has learned a direction.
    """
    proxy = ProxyMLP(latents.shape[1]).to(latents.device)
    optimizer = torch.optim.AdamW(proxy.parameters(), lr=lr)
    order = torch.randperm(len(latents), device=latents.device)
    n_val = max(1, round(val_fraction * len(latents)))
    val, train = order[:n_val], order[n_val:]

    def loss_on(index):
        return proxy_loss(*proxy(latents[index]), logits[index], lpips[index])

    best_loss, best_weights, epochs_since_best = float("inf"), None, 0
    for _ in range(max_epochs):
        for batch in train[torch.randperm(len(train), device=train.device)].split(batch_size):
            optimizer.zero_grad()
            loss_on(batch).backward()
            optimizer.step()

        with torch.no_grad():
            val_loss = loss_on(val).item()
        if val_loss < best_loss:
            best_loss, best_weights, epochs_since_best = val_loss, copy.deepcopy(proxy.state_dict()), 0
        else:
            epochs_since_best += 1
            if epochs_since_best >= patience:
                break
    proxy.load_state_dict(best_weights)
    return proxy.eval()
