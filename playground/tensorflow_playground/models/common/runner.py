"""Shared CLI runners for inference, cluster evaluation, and interactive latent exploration."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.dataset import (
    DEFAULT_DATASET_DIR,
    IDX_TO_CLASS,
    get_dataset_splits,
    preprocess_external_image,
)
from common.metrics import (
    compute_psnr_from_mse,
    evaluate_clustering,
    extract_latents_and_reconstruction_metrics,
)
from common.reproducibility import load_model_weights, set_seed
from common.visualization import plot_cluster_evaluation


def _pick_image_file_dialog(initial_dir: Optional[Path] = None) -> Optional[Path]:
    """Open an OS file dialog to let the user pick any image file."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Select an Image for Inference",
            initialdir=str(initial_dir) if initial_dir else None,
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        root.destroy()
        return Path(selected) if selected else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 1. Arbitrary Image Inference Runner
# ---------------------------------------------------------------------------
def run_inference_cli(
    model_name: str,
    model_factory: Callable[[], nn.Module],
    model_dir: Union[str, Path],
) -> None:
    """CLI entry point to infer and reconstruct any user-provided image."""
    model_dir = Path(model_dir).resolve()
    parser = argparse.ArgumentParser(
        description=f"{model_name} — Infer & Reconstruct Any Image"
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to any image file (opens file picker if omitted; falls back to random test sample).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional explicit path to weights/checkpoint file.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DEFAULT_DATASET_DIR),
        help="Path to shape_dataset (used only if no image is supplied).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(model_dir / "inference_result.png"),
        help="Output path to save the Original vs. Reconstruction plot.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed for deterministic fallback sample."
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save output image without opening an interactive window.",
    )
    args = parser.parse_args()

    set_seed(args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model_factory().to(device)
    loaded_from = load_model_weights(model, model_dir, device=device, weights_path=args.weights)
    model.eval()

    image_label = ""
    if args.image:
        img_tensor, _ = preprocess_external_image(args.image)
        image_label = Path(args.image).name
    else:
        picked = None if args.no_show else _pick_image_file_dialog(DEFAULT_DATASET_DIR)
        if picked is not None:
            img_tensor, _ = preprocess_external_image(picked)
            image_label = picked.name
        else:
            _, _, _, test_ds, _ = get_dataset_splits(root_dir=args.dataset, seed=args.seed)
            sample_img, sample_cls, _ = test_ds[0]
            img_tensor = sample_img.unsqueeze(0)
            image_label = f"test_sample_0 ({IDX_TO_CLASS[sample_cls]})"

    img_tensor = img_tensor.to(device)

    # Warm-up pass so latency measurement reflects steady-state inference
    with torch.no_grad():
        _ = model(img_tensor)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        recon, z = model(img_tensor)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    recon_clamped = recon.clamp(0.0, 1.0)
    mse = float(F.mse_loss(recon_clamped, img_tensor).item())
    psnr = compute_psnr_from_mse(mse)
    z_np = z.detach().cpu().numpy()[0]

    print(f"[{model_name}] Weights: {loaded_from.name} | Device: {device}")
    print(f"[{model_name}] Input: {image_label}")
    print(f"[{model_name}] Recon MSE: {mse:.6f} | PSNR: {psnr:.2f} dB | Latency: {latency_ms:.3f} ms")
    print(f"[{model_name}] Latent vector (dim={len(z_np)}): {[round(float(v), 4) for v in z_np]}")

    orig_np = np.transpose(img_tensor.detach().cpu().numpy()[0], (1, 2, 0))
    recon_np = np.transpose(recon_clamped.detach().cpu().numpy()[0], (1, 2, 0))

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(
        f"{model_name} Inference — {image_label}\n"
        f"MSE={mse:.6f} | PSNR={psnr:.2f} dB | Latency={latency_ms:.2f} ms",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].imshow(orig_np)
    axes[0].set_title("Input Image (128x128 RGB)")
    axes[0].axis("off")

    axes[1].imshow(recon_np)
    axes[1].set_title(f"Reconstruction (z_dim={len(z_np)})")
    axes[1].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    print(f"[{model_name}] Inference plot saved to {out_path}")

    if not args.no_show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Cluster Evaluation Runner
# ---------------------------------------------------------------------------
def run_cluster_cli(
    model_name: str,
    model_factory: Callable[[], nn.Module],
    model_dir: Union[str, Path],
    include_correlation_matrix: bool = False,
) -> None:
    """CLI entry point to visualize and quantitatively evaluate latent clusters."""
    model_dir = Path(model_dir).resolve()
    parser = argparse.ArgumentParser(
        description=f"{model_name} — Latent Space Cluster Visualization & Metrics"
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["test", "val", "train", "all"],
        default="test",
        help="Dataset split to evaluate (default: test — strictly held-out).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DEFAULT_DATASET_DIR),
        help="Path to shape_dataset.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional explicit path to weights/checkpoint.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default=str(model_dir / "cluster_evaluation.png"),
        help="Output path for cluster plot.",
    )
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model_factory().to(device)
    loaded_from = load_model_weights(model, model_dir, device=device, weights_path=args.weights)
    model.eval()

    full_ds, train_ds, val_ds, test_ds, _ = get_dataset_splits(
        root_dir=args.dataset, seed=args.seed
    )
    split_map = {"test": test_ds, "val": val_ds, "train": train_ds, "all": full_ds}
    selected_ds = split_map[args.split]
    loader = DataLoader(selected_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    latents, true_labels, recon_metrics = extract_latents_and_reconstruction_metrics(
        model, loader, device
    )
    cluster_metrics, cluster_ids = evaluate_clustering(
        latents, true_labels, n_clusters=3, seed=args.seed
    )

    print(f"[{model_name}] Loaded {loaded_from.name} | Split: {args.split} (n={len(selected_ds)})")
    print(f"[{model_name}] Recon Metrics:   {json.dumps(recon_metrics)}")
    print(f"[{model_name}] Cluster Metrics: {json.dumps(cluster_metrics)}")

    plot_path = plot_cluster_evaluation(
        latents=latents,
        true_labels=true_labels,
        cluster_ids=cluster_ids,
        cluster_metrics=cluster_metrics,
        save_path=args.output,
        model_name=model_name,
        split_name=args.split,
        include_correlation_matrix=include_correlation_matrix,
        show=not args.no_show,
    )
    print(f"[{model_name}] Cluster plot saved to {plot_path}")


# ---------------------------------------------------------------------------
# 3. Interactive Latent Space Explorer Runner
# ---------------------------------------------------------------------------
def _compute_latent_bounds(
    model: nn.Module, dataloader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """Derive unclipped per-dimension slider bounds from actual test-set latent distribution."""
    all_z = []
    model.eval()
    with torch.no_grad():
        for images, _, _ in dataloader:
            images = images.to(device)
            z = model.encode(images) if hasattr(model, "encode") else model(images)[1]
            all_z.append(z.detach().cpu().numpy())
    z_mat = np.vstack(all_z)
    z_min = z_mat.min(axis=0)
    z_max = z_mat.max(axis=0)
    span = np.maximum(z_max - z_min, 1.0)
    lows = z_min - 0.15 * span
    highs = z_max + 0.15 * span
    return lows, highs


def run_explorer_cli(
    model_name: str,
    model_factory: Callable[[], nn.Module],
    model_dir: Union[str, Path],
) -> None:
    """Launch an interactive latent-space explorer with dynamic bounds and external image support."""
    model_dir = Path(model_dir).resolve()
    parser = argparse.ArgumentParser(
        description=f"{model_name} — Interactive Latent Space Explorer"
    )
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Optional external image path to preload on launch.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Initialize UI and exit immediately (useful for automated smoke tests).",
    )
    args = parser.parse_args()

    set_seed(args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model_factory().to(device)
    load_model_weights(model, model_dir, device=device, weights_path=args.weights)
    model.eval()

    _, _, _, test_ds, _ = get_dataset_splits(root_dir=args.dataset, seed=args.seed)
    bounds_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
    lows, highs = _compute_latent_bounds(model, bounds_loader, device)

    latent_dim = len(lows)
    sample_loader = DataLoader(test_ds, batch_size=1, shuffle=True, num_workers=0)
    data_iter = iter(sample_loader)

    # Adaptive 1-column (<=8 dims) or 2-column (>8 dims) slider layout
    n_cols = 2 if latent_dim > 8 else 1
    rows_per_col = int(np.ceil(latent_dim / n_cols))
    slider_area_height = min(0.48, 0.08 + rows_per_col * 0.042)

    fig, (ax_orig, ax_recon) = plt.subplots(1, 2, figsize=(11.5, 8.5))
    fig.suptitle(f"{model_name} — Interactive Latent Space Explorer (dim={latent_dim})", fontsize=12, fontweight="bold")
    plt.subplots_adjust(bottom=slider_area_height + 0.08, top=0.88)

    ax_orig.set_title("Input Image (128x128)")
    ax_orig.axis("off")
    ax_recon.set_title("Latent Reconstruction")
    ax_recon.axis("off")

    blank_img = np.zeros((128, 128, 3), dtype=np.float32)
    img_disp_orig = ax_orig.imshow(blank_img)
    img_disp_recon = ax_recon.imshow(blank_img)

    state = {
        "current_z": torch.zeros(1, latent_dim, device=device),
        "current_orig": torch.zeros(1, 3, 128, 128, device=device),
        "programmatic": False,
        "data_iter": data_iter,
    }

    sliders = []
    top_y = slider_area_height + 0.01
    step_y = (slider_area_height - 0.06) / max(rows_per_col, 1)

    for i in range(latent_dim):
        col = i // rows_per_col
        row = i % rows_per_col
        if n_cols == 1:
            left, width = 0.14, 0.74
        else:
            left = 0.10 if col == 0 else 0.57
            width = 0.35
        y_pos = top_y - (row + 1) * step_y
        ax_s = fig.add_axes([left, y_pos, width, max(0.018, step_y * 0.58)])
        slider = Slider(
            ax_s,
            f"z[{i}]",
            float(lows[i]),
            float(highs[i]),
            valinit=0.0,
        )
        sliders.append(slider)

    def _update_reconstruction() -> None:
        with torch.no_grad():
            recon_t = model.decode(state["current_z"]).clamp(0.0, 1.0)
            mse = float(F.mse_loss(recon_t, state["current_orig"]).item())
            psnr = compute_psnr_from_mse(mse)
            recon_np = np.transpose(recon_t.cpu().numpy()[0], (1, 2, 0))
        img_disp_recon.set_data(recon_np)
        ax_recon.set_title(f"Reconstruction (MSE={mse:.5f}, PSNR={psnr:.1f} dB)")
        fig.canvas.draw_idle()

    def _set_image_tensor(img_t: torch.Tensor, title: str) -> None:
        img_t = img_t.to(device)
        state["current_orig"].copy_(img_t)
        with torch.no_grad():
            z = model.encode(img_t) if hasattr(model, "encode") else model(img_t)[1]
            state["current_z"].copy_(z)

        orig_np = np.transpose(img_t.cpu().numpy()[0], (1, 2, 0))
        img_disp_orig.set_data(orig_np)
        ax_orig.set_title(title)

        z_vals = state["current_z"][0].cpu().numpy()
        state["programmatic"] = True
        for i in range(latent_dim):
            val = float(z_vals[i])
            # Dynamically widen slider range if an out-of-distribution external image exceeds bounds
            if val < sliders[i].valmin or val > sliders[i].valmax:
                pad = max(abs(val) * 0.2, 1.0)
                new_min = min(sliders[i].valmin, val - pad)
                new_max = max(sliders[i].valmax, val + pad)
                sliders[i].valmin = new_min
                sliders[i].valmax = new_max
                sliders[i].ax.set_xlim(new_min, new_max)
            sliders[i].set_val(val)
        state["programmatic"] = False
        _update_reconstruction()

    def _on_slider_change(_val: float) -> None:
        if state["programmatic"]:
            return
        for i in range(latent_dim):
            state["current_z"][0, i] = sliders[i].val
        _update_reconstruction()

    for s in sliders:
        s.on_changed(_on_slider_change)

    def _load_random_test(_event) -> None:
        try:
            images, labels, _ = next(state["data_iter"])
        except StopIteration:
            state["data_iter"] = iter(sample_loader)
            images, labels, _ = next(state["data_iter"])
        cls_name = IDX_TO_CLASS[int(labels[0].item())]
        _set_image_tensor(images, f"Test Image (True: {cls_name})")

    def _load_external(_event) -> None:
        picked = _pick_image_file_dialog(DEFAULT_DATASET_DIR)
        if picked is None:
            return
        img_t, _ = preprocess_external_image(picked)
        _set_image_tensor(img_t, f"External: {picked.name}")

    def _reset_zero(_event) -> None:
        state["programmatic"] = True
        for i in range(latent_dim):
            zero_val = float(np.clip(0.0, sliders[i].valmin, sliders[i].valmax))
            state["current_z"][0, i] = zero_val
            sliders[i].set_val(zero_val)
        state["programmatic"] = False
        _update_reconstruction()

    ax_btn_rand = fig.add_axes([0.12, 0.015, 0.24, 0.045])
    ax_btn_ext = fig.add_axes([0.39, 0.015, 0.24, 0.045])
    ax_btn_zero = fig.add_axes([0.66, 0.015, 0.22, 0.045])

    btn_rand = Button(ax_btn_rand, "Load Random Test Image")
    btn_ext = Button(ax_btn_ext, "Load External Image...")
    btn_zero = Button(ax_btn_zero, "Reset Latent to Zero")

    btn_rand.on_clicked(_load_random_test)
    btn_ext.on_clicked(_load_external)
    btn_zero.on_clicked(_reset_zero)

    if args.image:
        img_t, _ = preprocess_external_image(args.image)
        _set_image_tensor(img_t, f"External: {Path(args.image).name}")
    else:
        _load_random_test(None)

    if not args.no_show:
        plt.show()
    plt.close(fig)
