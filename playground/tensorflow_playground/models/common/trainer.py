"""Reusable deterministic training, checkpointing, profiling, and evaluation engine."""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.dataset import DEFAULT_DATASET_DIR, create_dataloaders
from common.metrics import (
    benchmark_inference,
    compute_psnr_from_mse,
    evaluate_clustering,
    evaluate_latent_classification,
    extract_latents_and_reconstruction_metrics,
    get_hardware_info,
    get_model_footprint,
    get_process_ram_mb,
    get_vram_peak_mb,
    profile_computational_cost,
    reset_vram_peak,
)
from common.reproducibility import load_checkpoint, save_checkpoint, set_seed
from common.visualization import (
    plot_cluster_evaluation,
    plot_latent_cluster_evolution,
    plot_training_dynamics,
)

# Signature: loss_fn(recons, images, z) -> (total_loss_tensor, extra_scalar_dict)
LossCallable = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, Dict[str, float]],
]


def _select_snapshot_epochs(total_epochs: int, max_panels: int = 6) -> set:
    """Choose evenly spaced epochs (always including 1 and total_epochs) for cluster evolution."""
    if total_epochs <= max_panels:
        return set(range(1, total_epochs + 1))
    pts = np.linspace(1, total_epochs, num=max_panels)
    return {int(round(p)) for p in pts} | {1, total_epochs}


def _save_history_csv(history: List[Dict[str, Any]], csv_path: Path) -> None:
    if not history:
        return
    fieldnames: List[str] = []
    for row in history:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(row)


def run_training_pipeline(
    model_name: str,
    model: nn.Module,
    model_dir: Union[str, Path],
    loss_fn: LossCallable,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any] = None,
    scheduler_metric_mode: str = "plateau",
    epochs: int = 20,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    seed: int = 42,
    dataset_dir: Union[str, Path] = DEFAULT_DATASET_DIR,
    resume: bool = False,
    extra_config: Optional[Dict[str, Any]] = None,
    include_correlation_matrix: bool = False,
    show_plots: bool = False,
) -> Dict[str, Any]:
    """Execute full reproducible training, resource logging, dynamics tracking, and test evaluation."""
    model_dir = Path(model_dir).resolve()
    model_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed=seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    data = create_dataloaders(
        root_dir=dataset_dir,
        batch_size=batch_size,
        seed=seed,
        num_workers=0,
    )
    train_loader = data["train_loader"]
    train_eval_loader = data["train_eval_loader"]
    val_loader = data["val_loader"]
    test_loader = data["test_loader"]

    ckpt_latest_path = model_dir / "checkpoint_latest.pth"
    ckpt_best_path = model_dir / "checkpoint_best.pth"
    best_weights_path = model_dir / "best_weights.pth"
    history_csv_path = model_dir / "training_history.csv"
    metrics_json_path = model_dir / "metrics.json"
    snapshots_npz_path = model_dir / "latent_evolution_snapshots.npz"

    config: Dict[str, Any] = {
        "model_name": model_name,
        "model_class": model.__class__.__name__,
        "latent_dim": getattr(model, "latent_dim", None),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "seed": int(seed),
        "deterministic": True,
        "split_sizes": {k: len(v) for k, v in data["split_indices"].items()},
        **(extra_config or {}),
    }

    start_epoch = 1
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []
    snapshots: List[Dict[str, Any]] = []
    prior_training_time = 0.0

    if resume and ckpt_latest_path.exists():
        ckpt = load_checkpoint(
            ckpt_latest_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            restore_rng=True,
        )
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        history = list(ckpt.get("history", []))
        prior_training_time = float(ckpt.get("extra", {}).get("elapsed_training_time_sec", 0.0))

        # Reload previous latent evolution snapshots if present
        if snapshots_npz_path.exists():
            npz = np.load(snapshots_npz_path)
            ep_arr = npz["epochs"]
            lat_arr = npz["latents"]
            lbl_arr = npz["labels"]
            acc_arr = npz["val_latent_acc"]
            ari_arr = npz["val_kmeans_ari"]
            for i in range(len(ep_arr)):
                snapshots.append(
                    {
                        "epoch": int(ep_arr[i]),
                        "latents": lat_arr[i],
                        "labels": lbl_arr[i],
                        "val_latent_acc": float(acc_arr[i]),
                        "val_kmeans_ari": float(ari_arr[i]),
                    }
                )
        print(
            f"[{model_name}] Resumed from epoch {start_epoch - 1} "
            f"(best_val_loss={best_val_loss:.6f})"
        )

    snapshot_epochs = _select_snapshot_epochs(epochs, max_panels=6)

    reset_vram_peak(device)
    train_ram_peak_mb = get_process_ram_mb()
    t_train_start = time.perf_counter()

    print(
        f"[{model_name}] Training on {device} | "
        f"Train={len(data['train_dataset'])}, Val={len(data['val_dataset'])}, Test={len(data['test_dataset'])} | "
        f"Epochs={start_epoch}..{epochs} | Seed={seed}"
    )

    for epoch in range(start_epoch, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()

        running_loss = 0.0
        running_mse = 0.0
        n_train = 0

        for images, _, _ in train_loader:
            images = images.to(device)
            bs = images.size(0)

            optimizer.zero_grad(set_to_none=True)
            recons, z = model(images)
            loss, _ = loss_fn(recons, images, z)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * bs
            with torch.no_grad():
                mse_b = F.mse_loss(recons.clamp(0.0, 1.0), images, reduction="mean").item()
            running_mse += mse_b * bs
            n_train += bs

        avg_train_loss = running_loss / max(n_train, 1)
        avg_train_mse = running_mse / max(n_train, 1)

        # Validation phase (native loss + standardized reconstruction + latent probes)
        model.eval()
        val_loss_sum = 0.0
        val_mse_sum = 0.0
        val_extras_sum: Dict[str, float] = {}
        val_z_list: List[np.ndarray] = []
        val_y_list: List[np.ndarray] = []
        n_val = 0

        with torch.no_grad():
            for images, labels, _ in val_loader:
                images = images.to(device)
                bs = images.size(0)
                recons, z = model(images)
                loss, extras = loss_fn(recons, images, z)
                val_loss_sum += float(loss.item()) * bs
                val_mse_sum += (
                    F.mse_loss(recons.clamp(0.0, 1.0), images, reduction="mean").item() * bs
                )
                for k_ex, v_ex in extras.items():
                    val_extras_sum[k_ex] = val_extras_sum.get(k_ex, 0.0) + float(v_ex) * bs
                val_z_list.append(z.detach().cpu().numpy())
                val_y_list.append(labels.detach().cpu().numpy())
                n_val += bs

        avg_val_loss = val_loss_sum / max(n_val, 1)
        avg_val_mse = val_mse_sum / max(n_val, 1)
        val_psnr = compute_psnr_from_mse(avg_val_mse)
        avg_val_extras = {k: round(v / max(n_val, 1), 6) for k, v in val_extras_sum.items()}

        # Extract train latents (eval mode) for standardized latent classification accuracy
        train_z_list: List[np.ndarray] = []
        train_y_list: List[np.ndarray] = []
        with torch.no_grad():
            for images, labels, _ in train_eval_loader:
                images = images.to(device)
                z = model.encode(images) if hasattr(model, "encode") else model(images)[1]
                train_z_list.append(z.detach().cpu().numpy())
                train_y_list.append(labels.detach().cpu().numpy())

        train_z = np.vstack(train_z_list)
        train_y = np.concatenate(train_y_list)
        val_z = np.vstack(val_z_list)
        val_y = np.concatenate(val_y_list)

        cls_metrics = evaluate_latent_classification(train_z, train_y, val_z, val_y, k=5)
        val_cluster_metrics, _ = evaluate_clustering(val_z, val_y, n_clusters=3, seed=seed)

        if scheduler is not None:
            if scheduler_metric_mode == "plateau":
                scheduler.step(avg_val_loss)
            else:
                scheduler.step()

        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_time = time.perf_counter() - ep_t0
        cur_ram_mb = get_process_ram_mb()
        train_ram_peak_mb = max(train_ram_peak_mb, cur_ram_mb)
        cur_vram = get_vram_peak_mb(device)["vram_peak_allocated_mb"]

        record: Dict[str, Any] = {
            "epoch": epoch,
            "lr": current_lr,
            "epoch_time_sec": round(epoch_time, 4),
            "train_loss": round(avg_train_loss, 6),
            "val_loss": round(avg_val_loss, 6),
            "train_mse": round(avg_train_mse, 6),
            "val_mse": round(avg_val_mse, 6),
            "val_psnr_db": round(val_psnr, 4),
            "train_latent_acc": round(cls_metrics["knn_train_acc"], 4),
            "val_latent_acc": round(cls_metrics["knn_eval_acc"], 4),
            "val_kmeans_ari": val_cluster_metrics["kmeans_ari"],
            "val_kmeans_nmi": val_cluster_metrics["kmeans_nmi"],
            "val_silhouette": val_cluster_metrics["silhouette_true_labels"],
            "ram_rss_mb": round(cur_ram_mb, 2),
            "vram_peak_mb": cur_vram,
            **avg_val_extras,
        }
        history.append(record)

        if epoch in snapshot_epochs:
            # Replace existing snapshot if re-running same epoch
            snapshots = [s for s in snapshots if s["epoch"] != epoch]
            snapshots.append(
                {
                    "epoch": epoch,
                    "latents": val_z.copy(),
                    "labels": val_y.copy(),
                    "val_latent_acc": cls_metrics["knn_eval_acc"],
                    "val_kmeans_ari": val_cluster_metrics["kmeans_ari"],
                }
            )
            snapshots.sort(key=lambda s: s["epoch"])

        elapsed_so_far = prior_training_time + (time.perf_counter() - t_train_start)

        improved = avg_val_loss < best_val_loss
        if improved:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), best_weights_path)
            save_checkpoint(
                ckpt_best_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_val_loss=best_val_loss,
                history=history,
                config=config,
                extra={"elapsed_training_time_sec": elapsed_so_far},
            )

        save_checkpoint(
            ckpt_latest_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_val_loss=best_val_loss,
            history=history,
            config=config,
            extra={"elapsed_training_time_sec": elapsed_so_far},
        )

        # Persist history & snapshots incrementally
        _save_history_csv(history, history_csv_path)
        if snapshots:
            np.savez_compressed(
                snapshots_npz_path,
                epochs=np.array([s["epoch"] for s in snapshots], dtype=np.int64),
                latents=np.stack([s["latents"] for s in snapshots], axis=0),
                labels=np.stack([s["labels"] for s in snapshots], axis=0),
                val_latent_acc=np.array([s["val_latent_acc"] for s in snapshots], dtype=np.float32),
                val_kmeans_ari=np.array([s["val_kmeans_ari"] for s in snapshots], dtype=np.float32),
            )

        marker = " *BEST*" if improved else ""
        print(
            f"Epoch [{epoch:03d}/{epochs:03d}] | "
            f"Loss: {avg_train_loss:.4f}/{avg_val_loss:.4f} | "
            f"MSE: {avg_train_mse:.5f}/{avg_val_mse:.5f} | "
            f"LatentAcc: {cls_metrics['knn_eval_acc']*100:5.1f}% | "
            f"ARI: {val_cluster_metrics['kmeans_ari']:.3f} | "
            f"{epoch_time:.2f}s{marker}"
        )

    total_training_time = prior_training_time + (time.perf_counter() - t_train_start)
    train_vram_stats = get_vram_peak_mb(device)

    # Load best weights for final unbiased held-out test evaluation & inference profiling
    if best_weights_path.exists():
        try:
            best_sd = torch.load(best_weights_path, map_location=device, weights_only=True)
        except TypeError:
            best_sd = torch.load(best_weights_path, map_location=device)
        model.load_state_dict(best_sd)

    # Held-out test evaluation
    train_z_final, train_y_final, _ = extract_latents_and_reconstruction_metrics(
        model, train_eval_loader, device
    )
    test_z, test_y, test_recon_metrics = extract_latents_and_reconstruction_metrics(
        model, test_loader, device
    )
    test_cls_metrics = evaluate_latent_classification(
        train_z_final,
        train_y_final,
        test_z,
        test_y,
        k=5,
        include_linear_probe=True,
    )
    test_cluster_metrics, test_cluster_ids = evaluate_clustering(
        test_z, test_y, n_clusters=3, seed=seed
    )

    # Static footprint, computational cost (FLOPs/MACs), and runtime inference benchmark
    footprint = get_model_footprint(
        model,
        weights_path=best_weights_path,
        checkpoint_path=ckpt_best_path,
    )
    comp_cost = profile_computational_cost(
        model, input_shape=(1, 3, 128, 128), device=device
    )
    infer_bench = benchmark_inference(
        model,
        device=device,
        input_shape=(3, 128, 128),
        batch_size=min(batch_size, max(len(data["test_dataset"]), 1)),
    )

    # Visualizations
    plot_training_dynamics(
        history,
        save_path=model_dir / "training_dynamics.png",
        model_name=model_name,
        show=show_plots,
    )
    plot_latent_cluster_evolution(
        snapshots,
        save_path=model_dir / "latent_cluster_evolution.png",
        model_name=model_name,
        show=show_plots,
    )
    plot_cluster_evaluation(
        latents=test_z,
        true_labels=test_y,
        cluster_ids=test_cluster_ids,
        cluster_metrics=test_cluster_metrics,
        save_path=model_dir / "cluster_evaluation.png",
        model_name=model_name,
        split_name="test",
        include_correlation_matrix=include_correlation_matrix,
        show=show_plots,
    )

    avg_epoch_time = (
        float(np.mean([h["epoch_time_sec"] for h in history])) if history else 0.0
    )

    metrics_payload: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "config": config,
        "hardware": get_hardware_info(device),
        "computational_cost": {
            **comp_cost,
            "total_training_time_sec": round(total_training_time, 4),
            "avg_epoch_time_sec": round(avg_epoch_time, 4),
            "epochs_completed": len(history),
        },
        "memory_and_size": footprint,
        "runtime_resources": {
            "training_ram_peak_mb": round(train_ram_peak_mb, 2),
            "training_vram_peak_allocated_mb": train_vram_stats["vram_peak_allocated_mb"],
            "training_vram_peak_reserved_mb": train_vram_stats["vram_peak_reserved_mb"],
            **infer_bench,
        },
        "training_summary": {
            "best_val_loss": round(best_val_loss, 6),
            "final_train_loss": history[-1]["train_loss"] if history else None,
            "final_val_loss": history[-1]["val_loss"] if history else None,
            "final_val_mse": history[-1]["val_mse"] if history else None,
            "final_val_latent_acc": history[-1]["val_latent_acc"] if history else None,
        },
        "test_evaluation": {
            **test_recon_metrics,
            "latent_knn5_acc": round(test_cls_metrics["knn_eval_acc"], 4),
            "latent_linear_probe_acc": (
                round(test_cls_metrics["linear_probe_eval_acc"], 4)
                if not np.isnan(test_cls_metrics.get("linear_probe_eval_acc", np.nan))
                else None
            ),
            **test_cluster_metrics,
        },
        "artifacts": {
            "best_weights": best_weights_path.name,
            "checkpoint_best": ckpt_best_path.name,
            "checkpoint_latest": ckpt_latest_path.name,
            "training_history": history_csv_path.name,
            "training_dynamics_plot": "training_dynamics.png",
            "latent_cluster_evolution_plot": "latent_cluster_evolution.png",
            "cluster_evaluation_plot": "cluster_evaluation.png",
        },
    }

    with metrics_json_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(
        f"[{model_name}] Finished! Test MSE={test_recon_metrics['recon_mse']:.5f} | "
        f"PSNR={test_recon_metrics['recon_psnr_db']:.2f} dB | "
        f"SSIM={test_recon_metrics['recon_ssim']:.4f} | "
        f"5-NN Acc={test_cls_metrics['knn_eval_acc']*100:.1f}% | "
        f"ARI={test_cluster_metrics['kmeans_ari']:.3f} | "
        f"Latency={infer_bench['latency_single_ms_mean']:.2f} ms"
    )
    print(f"[{model_name}] Metrics saved to {metrics_json_path}")
    return metrics_payload
