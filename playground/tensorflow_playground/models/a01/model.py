"""Model a01: Baseline Convolutional Autoencoder (16D latent space)."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class ShapeClusteringAutoencoder(nn.Module):
    """Baseline 4-stage convolutional autoencoder with separate encode/decode interfaces."""

    def __init__(self, latent_dim: int = 16) -> None:
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: 128x128x3 -> 8x8x128
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.encoder_fc = nn.Linear(128 * 8 * 8, latent_dim)

        # Decoder: latent_dim -> 128x128x3
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 128 * 8 * 8),
            nn.ReLU(),
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        conv_out = self.encoder_conv(x)
        flattened = torch.flatten(conv_out, 1)
        return self.encoder_fc(flattened)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        fc_out = self.decoder_fc(z)
        reshaped = fc_out.view(-1, 128, 8, 8)
        return self.decoder_conv(reshaped)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(x)
        reconstruction = self.decode(latent)
        return reconstruction, latent
