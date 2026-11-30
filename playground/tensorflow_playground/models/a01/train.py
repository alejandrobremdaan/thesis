"""Train and evaluate model a01 with full resource profiling and reproducibility."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
PLAYGROUND_ROOT = MODEL_DIR.parent
if str(PLAYGROUND_ROOT) not in sys.path:
    sys.path.insert(0, str(PLAYGROUND_ROOT))
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

import torch.nn as nn
import torch.optim as optim

from common.dataset import DEFAULT_DATASET_DIR
from common.reproducibility import set_seed
from common.trainer import run_training_pipeline
from model import ShapeClusteringAutoencoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a01 ShapeClusteringAutoencoder")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET_DIR))
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training statefully from checkpoint_latest.pth if present.",
    )
    parser.add_argument("--show-plots", action="store_true")
    args = parser.parse_args()
    set_seed(args.seed, deterministic=True)

    model = ShapeClusteringAutoencoder(latent_dim=args.latent_dim)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    def loss_fn(recons, images, _z):
        loss = criterion(recons, images)
        return loss, {"val_native_mse": float(loss.item())}

    run_training_pipeline(
        model_name=MODEL_DIR.name,
        model=model,
        model_dir=MODEL_DIR,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        dataset_dir=args.dataset,
        resume=args.resume,
        extra_config={"loss_objective": "MSELoss"},
        include_correlation_matrix=False,
        show_plots=args.show_plots,
    )


if __name__ == "__main__":
    main()
