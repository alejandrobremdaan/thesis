"""Aggregate metrics across all aXX* models and generate comparison tables & plots."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np

PLAYGROUND_ROOT = Path(__file__).resolve().parent
MODEL_DIR_PATTERN = re.compile(r"^a\d{2}.*")


def discover_model_metrics(root_dir: Path) -> List[Dict[str, Any]]:
    """Find all aXX*/metrics.json files sorted by folder name."""
    records: List[Dict[str, Any]] = []
    for sub in sorted(root_dir.iterdir()):
        if not sub.is_dir() or not MODEL_DIR_PATTERN.match(sub.name):
            continue
        metrics_file = sub / "metrics.json"
        if not metrics_file.exists():
            continue
        with metrics_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
        data["_folder"] = sub
        records.append(data)
    return records


def flatten_record(data: Dict[str, Any]) -> Dict[str, Any]:
    cfg = data.get("config", {})
    cc = data.get("computational_cost", {})
    mem = data.get("memory_and_size", {})
    rt = data.get("runtime_resources", {})
    te = data.get("test_evaluation", {})
    return {
        "model": data.get("model_name"),
        "latent_dim": cfg.get("latent_dim"),
        "epochs": cc.get("epochs_completed"),
        "params": mem.get("total_parameters"),
        "dtype": mem.get("representation_type"),
        "weights_mb": mem.get("static_weights_disk_mb"),
        "mflops": cc.get("full_forward_mflops"),
        "train_time_s": cc.get("total_training_time_sec"),
        "train_ram_mb": rt.get("training_ram_peak_mb"),
        "train_vram_mb": rt.get("training_vram_peak_allocated_mb"),
        "infer_vram_mb": rt.get("inference_vram_peak_allocated_mb"),
        "latency_ms": rt.get("latency_single_ms_mean"),
        "throughput_ips": rt.get("throughput_images_per_sec"),
        "test_mse": te.get("recon_mse"),
        "test_psnr_db": te.get("recon_psnr_db"),
        "test_ssim": te.get("recon_ssim"),
        "latent_knn5_acc": te.get("latent_knn5_acc"),
        "latent_lin_acc": te.get("latent_linear_probe_acc"),
        "kmeans_ari": te.get("kmeans_ari"),
        "kmeans_nmi": te.get("kmeans_nmi"),
        "silhouette": te.get("silhouette_true_labels"),
        "offdiag_corr": te.get("mean_abs_offdiag_corr"),
    }


def print_console_table(rows: List[Dict[str, Any]]) -> None:
    cols = [
        ("model", "Model", 20),
        ("latent_dim", "z", 4),
        ("params", "Params", 11),
        ("weights_mb", "Size(MB)", 9),
        ("mflops", "MFLOPs", 9),
        ("latency_ms", "Lat(ms)", 8),
        ("throughput_ips", "Img/s", 8),
        ("test_mse", "TestMSE", 9),
        ("test_psnr_db", "PSNR", 7),
        ("latent_knn5_acc", "5NN-Acc", 8),
        ("kmeans_ari", "ARI", 7),
        ("offdiag_corr", "|Corr|", 7),
    ]
    header = " | ".join(label.ljust(w) for _, label, w in cols)
    sep = "-+-".join("-" * w for _, _, w in cols)
    print("\n" + header)
    print(sep)
    for r in rows:
        vals = []
        for key, _, w in cols:
            v = r.get(key)
            if v is None:
                s = "N/A"
            elif isinstance(v, float):
                s = f"{v:.4f}" if key in ("test_mse", "offdiag_corr") else f"{v:.2f}"
            else:
                s = str(v)
            vals.append(s.ljust(w))
        print(" | ".join(vals))
    print()


def plot_comparison_bars(rows: List[Dict[str, Any]], save_path: Path, show: bool) -> None:
    names = [r["model"] for r in rows]
    x = np.arange(len(names))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Autoencoder Architecture Comparison Summary", fontsize=14, fontweight="bold")

    # 1. Reconstruction Quality (MSE & PSNR)
    ax = axes[0, 0]
    mses = [r["test_mse"] or 0.0 for r in rows]
    bars = ax.bar(x, mses, color="#4D96FF", alpha=0.85)
    ax.set_title("Held-Out Test Reconstruction MSE (Lower is Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("MSE")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b, val in zip(bars, mses):
        ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    # 2. Latent Separability & Clustering
    ax = axes[0, 1]
    width = 0.28
    acc = [r["latent_knn5_acc"] or 0.0 for r in rows]
    ari = [r["kmeans_ari"] or 0.0 for r in rows]
    nmi = [r["kmeans_nmi"] or 0.0 for r in rows]
    ax.bar(x - width, acc, width, label="5-NN Acc", color="#6BCB77")
    ax.bar(x, ari, width, label="K-Means ARI", color="#FF6B6B")
    ax.bar(x + width, nmi, width, label="K-Means NMI", color="#FFB84C")
    ax.set_title("Latent Representation & Clustering Quality (Higher is Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # 3. Model Size & Computational Cost
    ax = axes[1, 0]
    mflops = [r["mflops"] or 0.0 for r in rows]
    bars = ax.bar(x, mflops, color="#9B5DE5", alpha=0.85)
    ax.set_title("Forward Pass Computational Cost (MFLOPs)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("MFLOPs")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b, val in zip(bars, mflops):
        ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    # 4. Single-Image Inference Latency
    ax = axes[1, 1]
    lats = [r["latency_ms"] or 0.0 for r in rows]
    bars = ax.bar(x, lats, color="#F15BB5", alpha=0.85)
    ax.set_title("Single-Image Inference Latency (ms, Lower is Better)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Latency (ms)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b, val in zip(bars, lats):
        ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def plot_overlaid_curves(records: List[Dict[str, Any]], save_path: Path, show: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Cross-Model Training Dynamics Comparison", fontsize=13, fontweight="bold")
    has_data = False

    for rec in records:
        hist_path = Path(rec["_folder"]) / "training_history.csv"
        if not hist_path.exists():
            continue
        with hist_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        has_data = True
        epochs = [int(r["epoch"]) for r in rows]
        val_mse = [float(r["val_mse"]) for r in rows]
        val_acc = [float(r["val_latent_acc"]) * 100.0 for r in rows]
        label = rec["model_name"]
        axes[0].plot(epochs, val_mse, marker="o", markersize=3, label=label)
        axes[1].plot(epochs, val_acc, marker="s", markersize=3, label=label)

    if not has_data:
        plt.close(fig)
        return

    axes[0].set_title("Validation Reconstruction MSE vs. Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Val MSE")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].set_title("Validation Latent Classification Accuracy (5-NN) vs. Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 105)
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(save_path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare all trained aXX* autoencoder models.")
    parser.add_argument("--root", type=str, default=str(PLAYGROUND_ROOT))
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    root_dir = Path(args.root).resolve()
    records = discover_model_metrics(root_dir)
    if not records:
        print(f"No aXX*/metrics.json files found in {root_dir}. Train at least one model first.")
        return

    rows = [flatten_record(r) for r in records]
    print_console_table(rows)

    csv_out = root_dir / "model_comparison.csv"
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Comparison table saved to {csv_out}")

    bars_out = root_dir / "model_comparison.png"
    plot_comparison_bars(rows, bars_out, show=not args.no_show)
    print(f"Comparison summary chart saved to {bars_out}")

    curves_out = root_dir / "comparison_curves.png"
    plot_overlaid_curves(records, curves_out, show=not args.no_show)
    print(f"Overlaid training curves saved to {curves_out}")


if __name__ == "__main__":
    main()
