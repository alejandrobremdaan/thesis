"""Standardized plotting utilities for training dynamics, cluster evolution, and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from common.dataset import CLASS_COLORS, CLUSTER_COLORS, IDX_TO_CLASS


def plot_training_dynamics(
    history: List[Dict[str, Any]],
    save_path: Union[str, Path],
    model_name: str = "Autoencoder",
    show: bool = False,
) -> Path:
    """Plot 2x2 training dynamics: Native Loss, Recon MSE, Latent Accuracy, and Clustering."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_mse = [h["train_mse"] for h in history]
    val_mse = [h["val_mse"] for h in history]
    train_acc = [h.get("train_latent_acc", np.nan) * 100.0 for h in history]
    val_acc = [h.get("val_latent_acc", np.nan) * 100.0 for h in history]
    val_ari = [h.get("val_kmeans_ari", np.nan) for h in history]
    val_sil = [
        h["val_silhouette"] if h.get("val_silhouette") is not None else np.nan
        for h in history
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"{model_name} — Training Dynamics", fontsize=14, fontweight="bold")

    # Panel 1: Native Training Objective
    ax = axes[0, 0]
    ax.plot(epochs, train_loss, label="Train Loss", marker="o", markersize=3, linewidth=1.8)
    ax.plot(epochs, val_loss, label="Val Loss", marker="s", markersize=3, linewidth=1.8)
    ax.set_title("Native Objective Loss vs. Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Standardized Reconstruction MSE
    ax = axes[0, 1]
    ax.plot(epochs, train_mse, label="Train Recon MSE", marker="o", markersize=3, linewidth=1.8)
    ax.plot(epochs, val_mse, label="Val Recon MSE", marker="s", markersize=3, linewidth=1.8)
    ax.set_title("Standardized Reconstruction MSE vs. Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel 3: Latent Space Classification Accuracy (5-NN probe)
    ax = axes[1, 0]
    ax.plot(epochs, train_acc, label="Train Latent Acc (5-NN)", marker="o", markersize=3, linewidth=1.8)
    ax.plot(epochs, val_acc, label="Val Latent Acc (5-NN)", marker="s", markersize=3, linewidth=1.8)
    ax.set_title("Latent Classification Accuracy vs. Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    # Panel 4: Latent Clustering Quality
    ax = axes[1, 1]
    ax.plot(epochs, val_ari, label="Val K-Means ARI", marker="o", markersize=3, linewidth=1.8)
    ax.plot(epochs, val_sil, label="Val Silhouette (True Labels)", marker="s", markersize=3, linewidth=1.8)
    ax.set_title("Validation Latent Clustering Quality vs. Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.25, 1.05)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)
    return save_path


def plot_latent_cluster_evolution(
    snapshots: List[Dict[str, Any]],
    save_path: Union[str, Path],
    model_name: str = "Autoencoder",
    show: bool = False,
) -> Optional[Path]:
    """Plot 2D PCA latent cluster progression across training epochs."""
    if not snapshots:
        return None

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Fit shared PCA basis on the final snapshot so axes remain consistent across panels
    final_z = snapshots[-1]["latents"]
    n_comp = min(2, final_z.shape[1], final_z.shape[0])
    pca = PCA(n_components=n_comp)
    pca.fit(final_z)

    n_panels = len(snapshots)
    ncols = min(3, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.6 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    fig.suptitle(
        f"{model_name} — Latent Cluster Evolution (Shared Final-Epoch PCA Basis)",
        fontsize=13,
        fontweight="bold",
    )

    for idx, snap in enumerate(snapshots):
        ax = axes_flat[idx]
        coords = pca.transform(snap["latents"])
        if coords.shape[1] == 1:
            coords = np.hstack([coords, np.zeros_like(coords)])
        labels = snap["labels"]

        for cls_idx in sorted(IDX_TO_CLASS.keys()):
            mask = labels == cls_idx
            if np.any(mask):
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    c=CLASS_COLORS[cls_idx],
                    label=IDX_TO_CLASS[cls_idx],
                    alpha=0.65,
                    edgecolors="none",
                    s=24,
                )

        ep = snap["epoch"]
        acc_str = f"Acc={snap['val_latent_acc']*100:.1f}%" if "val_latent_acc" in snap else ""
        ari_str = f"ARI={snap['val_kmeans_ari']:.2f}" if "val_kmeans_ari" in snap else ""
        subtitle = f"Epoch {ep}"
        if acc_str or ari_str:
            subtitle += f" ({', '.join(s for s in [acc_str, ari_str] if s)})"
        ax.set_title(subtitle, fontsize=10)
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.grid(True, linestyle="--", alpha=0.35)
        if idx == 0:
            ax.legend(title="Shape", fontsize=8)

    for idx in range(n_panels, len(axes_flat)):
        axes_flat[idx].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)
    return save_path


def plot_cluster_evaluation(
    latents: np.ndarray,
    true_labels: np.ndarray,
    cluster_ids: np.ndarray,
    cluster_metrics: Dict[str, Any],
    save_path: Union[str, Path],
    model_name: str = "Autoencoder",
    split_name: str = "test",
    include_correlation_matrix: bool = False,
    show: bool = False,
) -> Path:
    """Plot 2D PCA colored by true labels and K-Means clusters (+ optional correlation matrix)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    n_comp = min(2, latents.shape[1], latents.shape[0])
    pca = PCA(n_components=n_comp)
    coords = pca.fit_transform(latents)
    if coords.shape[1] == 1:
        coords = np.hstack([coords, np.zeros_like(coords)])
    var_ratio = pca.explained_variance_ratio_
    pc1_var = var_ratio[0] * 100.0 if len(var_ratio) > 0 else 0.0
    pc2_var = var_ratio[1] * 100.0 if len(var_ratio) > 1 else 0.0

    n_panels = 3 if include_correlation_matrix else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 5.6))
    axes = np.atleast_1d(axes)

    ari = cluster_metrics.get("kmeans_ari")
    nmi = cluster_metrics.get("kmeans_nmi")
    sil = cluster_metrics.get("silhouette_true_labels")
    summary_str = f"ARI={ari:.3f} | NMI={nmi:.3f}"
    if sil is not None:
        summary_str += f" | Silhouette={sil:.3f}"

    fig.suptitle(
        f"{model_name} — Latent Space Evaluation ({split_name} split)\n{summary_str}",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1: True Labels
    ax0 = axes[0]
    for cls_idx in sorted(IDX_TO_CLASS.keys()):
        mask = true_labels == cls_idx
        if np.any(mask):
            ax0.scatter(
                coords[mask, 0],
                coords[mask, 1],
                c=CLASS_COLORS[cls_idx],
                label=IDX_TO_CLASS[cls_idx],
                alpha=0.65,
                edgecolors="none",
                s=30,
            )
    ax0.set_title("PCA Projection — True Shape Labels")
    ax0.set_xlabel(f"PC 1 ({pc1_var:.1f}% var)")
    ax0.set_ylabel(f"PC 2 ({pc2_var:.1f}% var)")
    ax0.legend(title="True Shape")
    ax0.grid(True, linestyle="--", alpha=0.4)

    # Panel 2: K-Means Clusters
    ax1 = axes[1]
    for cid in sorted(np.unique(cluster_ids)):
        mask = cluster_ids == cid
        color = CLUSTER_COLORS[int(cid) % len(CLUSTER_COLORS)]
        ax1.scatter(
            coords[mask, 0],
            coords[mask, 1],
            c=color,
            label=f"Cluster {cid}",
            alpha=0.65,
            edgecolors="none",
            s=30,
        )
    ax1.set_title(f"PCA Projection — K-Means Assignments (k={len(np.unique(cluster_ids))})")
    ax1.set_xlabel(f"PC 1 ({pc1_var:.1f}% var)")
    ax1.set_ylabel(f"PC 2 ({pc2_var:.1f}% var)")
    ax1.legend(title="K-Means")
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Optional Panel 3: Latent Absolute Correlation Matrix
    if include_correlation_matrix:
        ax2 = axes[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            z_corr = np.corrcoef(latents, rowvar=False)
        z_corr = np.nan_to_num(z_corr, nan=0.0)
        cax = ax2.matshow(np.abs(z_corr), cmap="Blues", vmin=0.0, vmax=1.0)
        ax2.set_title(
            f"Latent |Correlation| Matrix\n(Mean |off-diag|={cluster_metrics.get('mean_abs_offdiag_corr', 0.0):.3f})"
        )
        dim = latents.shape[1]
        ax2.set_xticks(range(dim))
        ax2.set_yticks(range(dim))
        ax2.set_xlabel("Latent Dim")
        ax2.set_ylabel("Latent Dim")
        fig.colorbar(cax, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(save_path, dpi=250)
    if show:
        plt.show()
    plt.close(fig)
    return save_path
