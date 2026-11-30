"""Model a10_model_v_ortho: Orthogonal Autoencoder (8D disentangled latent space)."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class OrthogonalAutoencoder(nn.Module):
    """Convolutional autoencoder with BatchNorm trained under covariance orthogonality penalty."""

    def __init__(self, latent_dim: int = 8) -> None:
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: 128x128x3 -> 8x8x256
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.fc_encode = nn.Linear(256 * 8 * 8, latent_dim)

        # Decoder: latent_dim -> 128x128x3
        self.fc_decode = nn.Sequential(
            nn.Linear(latent_dim, 256 * 8 * 8),
            nn.ReLU(),
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder_conv(x)
        flat = torch.flatten(feat, 1)
        return self.fc_encode(flat)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_decode(z)
        h = h.view(-1, 256, 8, 8)
        return self.decoder_conv(h)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        recon = self.decode(z)
        return recon, z


def covariance_penalty(z: torch.Tensor) -> torch.Tensor:
    """Compute Frobenius norm of the off-diagonal covariance matrix elements."""
    batch_size = z.size(0)
    if batch_size <= 1:
        return torch.tensor(0.0, device=z.device)

    z_centered = z - z.mean(dim=0, keepdim=True)
    cov_matrix = (z_centered.t() @ z_centered) / float(batch_size - 1)
    diag = torch.diag(torch.diag(cov_matrix))
    off_diag = cov_matrix - diag
    return torch.norm(off_diag, p="fro")
