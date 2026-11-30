"""Visualize and quantitatively evaluate latent clusters for model a01."""

from __future__ import annotations

import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
PLAYGROUND_ROOT = MODEL_DIR.parent
if str(PLAYGROUND_ROOT) not in sys.path:
    sys.path.insert(0, str(PLAYGROUND_ROOT))
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from common.runner import run_cluster_cli
from model import ShapeClusteringAutoencoder


if __name__ == "__main__":
    run_cluster_cli(
        model_name=MODEL_DIR.name,
        model_factory=lambda: ShapeClusteringAutoencoder(latent_dim=16),
        model_dir=MODEL_DIR,
        include_correlation_matrix=False,
    )
