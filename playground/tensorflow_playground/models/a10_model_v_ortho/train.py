"""Train and evaluate model a10_model_v_ortho with full resource profiling and reproducibility."""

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
from model import OrthogonalAutoencoder, covariance_penalty


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a10_model_v_ortho OrthogonalAutoencoder")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--recon-weight", type=float, default=10.0)
    parser.add_argument("--ortho-weight", type=float, default=5.0)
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

    model = OrthogonalAutoencoder(latent_dim=args.latent_dim)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    # Deprecated verbose=True removed for PyTorch 2.2+ / 2.6+ compatibility
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    criterion_recon = nn.BCELoss()

    def loss_fn(recons, images, z):
        l_recon = criterion_recon(recons, images)
        l_ortho = covariance_penalty(z)
        total = (args.recon_weight * l_recon) + (args.ortho_weight * l_ortho)
        return total, {
            "val_recon_bce": float(l_recon.item()),
            "val_ortho_penalty": float(l_ortho.item()),
        }

    run_training_pipeline(
        model_name=MODEL_DIR.name,
        model=model,
        model_dir=MODEL_DIR,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        scheduler_metric_mode="plateau",
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        dataset_dir=args.dataset,
        resume=args.resume,
        extra_config={
            "loss_objective": f"{args.recon_weight}*BCELoss + {args.ortho_weight}*CovariancePenalty",
            "recon_weight": args.recon_weight,
            "ortho_weight": args.ortho_weight,
            "scheduler": "ReduceLROnPlateau(factor=0.5, patience=3)",
        },
        include_correlation_matrix=True,
        show_plots=args.show_plots,
    )


if __name__ == "__main__":
    main()
