"""Computational cost, memory footprint, runtime utilization, and quality metrics."""

from __future__ import annotations

import itertools
import math
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.neighbors import KNeighborsClassifier
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

try:
    import resource
except ImportError:  # pragma: no cover
    resource = None

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover
    linear_sum_assignment = None


# ---------------------------------------------------------------------------
# System & Memory Inspection
# ---------------------------------------------------------------------------
def get_hardware_info(device: torch.device) -> Dict[str, Any]:
    """Collect host CPU/OS and GPU/ROCm device metadata."""
    info: Dict[str, Any] = {
        "device": str(device),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "gpu_total_vram_mb": None,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["gpu_total_vram_mb"] = round(props.total_memory / (1024**2), 2)
    return info


def get_process_ram_mb() -> float:
    """Return current process RSS memory usage in megabytes."""
    if psutil is not None:
        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024**2)
    if resource is not None:
        # On Linux ru_maxrss is in KB; on macOS it is in bytes
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() == "Darwin":
            return float(rss) / (1024**2)
        return float(rss) / 1024.0
    return 0.0


def reset_vram_peak(device: torch.device) -> None:
    """Reset CUDA/ROCm peak memory counters for isolated phase profiling."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def get_vram_peak_mb(device: torch.device) -> Dict[str, Optional[float]]:
    """Read peak allocated and reserved GPU VRAM in MB (None on CPU)."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        return {
            "vram_peak_allocated_mb": round(
                torch.cuda.max_memory_allocated(device) / (1024**2), 4
            ),
            "vram_peak_reserved_mb": round(
                torch.cuda.max_memory_reserved(device) / (1024**2), 4
            ),
        }
    return {
        "vram_peak_allocated_mb": None,
        "vram_peak_reserved_mb": None,
    }


# ---------------------------------------------------------------------------
# Static Model Footprint & Computational Cost (MACs / FLOPs)
# ---------------------------------------------------------------------------
def get_model_footprint(
    model: nn.Module,
    weights_path: Optional[Union[str, Path]] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Compute parameter counts, dtype representation, and static memory/disk sizes."""
    total_params = 0
    trainable_params = 0
    param_bytes = 0
    dtype_counts: Dict[str, int] = {}

    for p in model.parameters():
        n = p.numel()
        total_params += n
        if p.requires_grad:
            trainable_params += n
        param_bytes += n * p.element_size()
        dtype_name = str(p.dtype)
        dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + n

    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    total_in_memory_mb = (param_bytes + buffer_bytes) / (1024**2)

    primary_dtype = (
        max(dtype_counts.items(), key=lambda kv: kv[1])[0]
        if dtype_counts
        else "unknown"
    )

    weights_disk_mb = None
    if weights_path is not None and Path(weights_path).exists():
        weights_disk_mb = round(Path(weights_path).stat().st_size / (1024**2), 4)

    checkpoint_disk_mb = None
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        checkpoint_disk_mb = round(Path(checkpoint_path).stat().st_size / (1024**2), 4)

    return {
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "non_trainable_parameters": int(total_params - trainable_params),
        "representation_type": primary_dtype,
        "dtype_breakdown": dtype_counts,
        "in_memory_params_mb": round(param_bytes / (1024**2), 4),
        "in_memory_total_mb": round(total_in_memory_mb, 4),
        "static_weights_disk_mb": weights_disk_mb,
        "stateful_checkpoint_disk_mb": checkpoint_disk_mb,
    }


def _register_mac_hooks(module: nn.Module, records: List[Dict[str, Any]]) -> List[Any]:
    """Attach pure-PyTorch forward hooks to count MACs/FLOPs per supported layer."""
    handles = []

    def _hook(mod: nn.Module, inputs: Tuple[torch.Tensor, ...], output: Any) -> None:
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            return
        out = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(out, torch.Tensor):
            return

        macs = 0
        extra_flops = 0

        if isinstance(mod, nn.Conv2d):
            batch, out_c, out_h, out_w = out.shape
            k_h, k_w = mod.kernel_size
            in_c_per_group = mod.in_channels // mod.groups
            macs = batch * out_c * out_h * out_w * in_c_per_group * k_h * k_w
            if mod.bias is not None:
                extra_flops += batch * out_c * out_h * out_w

        elif isinstance(mod, nn.ConvTranspose2d):
            batch, in_c, in_h, in_w = inputs[0].shape
            k_h, k_w = mod.kernel_size
            out_c_per_group = mod.out_channels // mod.groups
            # Each input spatial element multiplies with (out_c_per_group * k_h * k_w) weights
            macs = batch * in_c * in_h * in_w * out_c_per_group * k_h * k_w
            if mod.bias is not None:
                extra_flops += out.numel()

        elif isinstance(mod, nn.Linear):
            # Support arbitrary leading dimensions
            leading = int(out.numel() // mod.out_features)
            macs = leading * mod.in_features * mod.out_features
            if mod.bias is not None:
                extra_flops += out.numel()

        elif isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            # Inference BN: subtract mean, divide std, scale, shift (~2 MACs or 4 FLOPs/elem)
            extra_flops += 2 * out.numel() if not mod.affine else 4 * out.numel()

        elif isinstance(mod, (nn.ReLU, nn.LeakyReLU, nn.Sigmoid, nn.Tanh, nn.GELU)):
            extra_flops += out.numel()

        if macs > 0 or extra_flops > 0:
            records.append(
                {
                    "layer": mod.__class__.__name__,
                    "macs": int(macs),
                    "flops": int(2 * macs + extra_flops),
                }
            )

    for m in module.modules():
        if isinstance(
            m,
            (
                nn.Conv2d,
                nn.ConvTranspose2d,
                nn.Linear,
                nn.BatchNorm1d,
                nn.BatchNorm2d,
                nn.BatchNorm3d,
                nn.ReLU,
                nn.LeakyReLU,
                nn.Sigmoid,
                nn.Tanh,
                nn.GELU,
            ),
        ):
            handles.append(m.register_forward_hook(_hook))

    return handles


def profile_computational_cost(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 3, 128, 128),
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Compute exact layer-by-layer MACs and FLOPs for full forward and encode-only passes."""
    was_training = model.training
    model.eval()
    dummy = torch.zeros(input_shape, device=device)

    full_records: List[Dict[str, Any]] = []
    handles = _register_mac_hooks(model, full_records)
    try:
        with torch.no_grad():
            _ = model(dummy)
    finally:
        for h in handles:
            h.remove()

    full_macs = sum(r["macs"] for r in full_records)
    full_flops = sum(r["flops"] for r in full_records)

    enc_macs, enc_flops = None, None
    if hasattr(model, "encode"):
        enc_records: List[Dict[str, Any]] = []
        handles = _register_mac_hooks(model, enc_records)
        try:
            with torch.no_grad():
                _ = model.encode(dummy)
        finally:
            for h in handles:
                h.remove()
        enc_macs = sum(r["macs"] for r in enc_records)
        enc_flops = sum(r["flops"] for r in enc_records)

    if was_training:
        model.train()

    return {
        "input_shape": list(input_shape),
        "full_forward_macs": int(full_macs),
        "full_forward_flops": int(full_flops),
        "full_forward_mflops": round(full_flops / 1e6, 4),
        "encoder_macs": int(enc_macs) if enc_macs is not None else None,
        "encoder_flops": int(enc_flops) if enc_flops is not None else None,
        "encoder_mflops": round(enc_flops / 1e6, 4) if enc_flops is not None else None,
    }


# ---------------------------------------------------------------------------
# Runtime Inference Benchmarking (Latency, Throughput, Memory)
# ---------------------------------------------------------------------------
def benchmark_inference(
    model: nn.Module,
    device: torch.device,
    input_shape: Tuple[int, int, int] = (3, 128, 128),
    batch_size: int = 64,
    warmup_runs: int = 10,
    timed_runs: int = 50,
    batch_timed_runs: int = 20,
) -> Dict[str, Any]:
    """Measure single-image latency (ms), batched throughput (img/s), and peak inference memory."""
    was_training = model.training
    model.eval()

    single_x = torch.randn((1, *input_shape), device=device)
    batch_x = torch.randn((batch_size, *input_shape), device=device)

    def _sync() -> None:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)

    reset_vram_peak(device)
    ram_peak = get_process_ram_mb()

    # Warm-up (single image)
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(single_x)
        _sync()

    # Timed single-image full forward (encode + decode)
    latencies_ms: List[float] = []
    with torch.no_grad():
        for _ in range(timed_runs):
            _sync()
            t0 = time.perf_counter()
            _ = model(single_x)
            _sync()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            ram_peak = max(ram_peak, get_process_ram_mb())

    # Timed single-image encoder-only latency
    enc_latencies_ms: List[float] = []
    if hasattr(model, "encode"):
        with torch.no_grad():
            for _ in range(timed_runs):
                _sync()
                t0 = time.perf_counter()
                _ = model.encode(single_x)
                _sync()
                enc_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # Batched throughput
    with torch.no_grad():
        for _ in range(max(3, warmup_runs // 2)):
            _ = model(batch_x)
        _sync()

        t0 = time.perf_counter()
        for _ in range(batch_timed_runs):
            _ = model(batch_x)
            ram_peak = max(ram_peak, get_process_ram_mb())
        _sync()
        batch_elapsed = time.perf_counter() - t0

    throughput_ips = (batch_size * batch_timed_runs) / max(batch_elapsed, 1e-9)
    vram_stats = get_vram_peak_mb(device)

    if was_training:
        model.train()

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    enc_arr = np.array(enc_latencies_ms, dtype=np.float64) if enc_latencies_ms else None

    return {
        "latency_single_ms_mean": round(float(lat_arr.mean()), 4),
        "latency_single_ms_std": round(float(lat_arr.std()), 4),
        "latency_single_ms_median": round(float(np.median(lat_arr)), 4),
        "latency_single_ms_p95": round(float(np.percentile(lat_arr, 95)), 4),
        "encoder_latency_single_ms_mean": (
            round(float(enc_arr.mean()), 4) if enc_arr is not None else None
        ),
        "throughput_batch_size": int(batch_size),
        "throughput_images_per_sec": round(float(throughput_ips), 2),
        "inference_ram_peak_mb": round(float(ram_peak), 2),
        "inference_vram_peak_allocated_mb": vram_stats["vram_peak_allocated_mb"],
        "inference_vram_peak_reserved_mb": vram_stats["vram_peak_reserved_mb"],
    }


# ---------------------------------------------------------------------------
# Standardized Reconstruction & Latent Quality Metrics
# ---------------------------------------------------------------------------
def compute_psnr_from_mse(mse: float, max_val: float = 1.0) -> float:
    """Compute PSNR (dB) from scalar MSE."""
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10((max_val**2) / mse))


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    window_2d = g[:, None] * g[None, :]
    return window_2d.expand(channels, 1, window_size, window_size).contiguous()


def compute_batch_ssim(
    recon: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Pure-PyTorch mean SSIM over a batch of images in [0, 1]."""
    channels = target.size(1)
    window = _gaussian_window(window_size, sigma, channels, target.device)
    pad = window_size // 2

    mu1 = F.conv2d(recon, window, padding=pad, groups=channels)
    mu2 = F.conv2d(target, window, padding=pad, groups=channels)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(recon * recon, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(recon * target, window, padding=pad, groups=channels) - mu1_mu2

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean().item())


def compute_clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute optimal one-to-one cluster-to-class accuracy (Hungarian matching)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    classes = np.unique(y_true)
    clusters = np.unique(y_pred)
    dim = max(len(classes), len(clusters), int(y_true.max()) + 1, int(y_pred.max()) + 1)

    contingency = np.zeros((dim, dim), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        contingency[t, p] += 1

    if linear_sum_assignment is not None:
        row_ind, col_ind = linear_sum_assignment(contingency.max() - contingency)
        matched = contingency[row_ind, col_ind].sum()
    else:
        matched = max(
            sum(contingency[i, perm[i]] for i in range(dim))
            for perm in itertools.permutations(range(dim))
        )
    return float(matched) / max(len(y_true), 1)


def compute_off_diagonal_correlation(latents: np.ndarray) -> float:
    """Compute mean absolute off-diagonal Pearson correlation across latent dimensions."""
    if latents.ndim != 2 or latents.shape[1] < 2 or latents.shape[0] < 3:
        return 0.0
    # Guard against constant latent columns
    std = latents.std(axis=0)
    valid = std > 1e-8
    if valid.sum() < 2:
        return 0.0
    corr = np.corrcoef(latents[:, valid], rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    mask = ~np.eye(corr.shape[0], dtype=bool)
    return float(np.abs(corr[mask]).mean())


def evaluate_latent_classification(
    train_z: np.ndarray,
    train_y: np.ndarray,
    eval_z: np.ndarray,
    eval_y: np.ndarray,
    k: int = 5,
    include_linear_probe: bool = False,
) -> Dict[str, float]:
    """Evaluate downstream shape classification accuracy directly from latent embeddings."""
    results: Dict[str, float] = {}
    effective_k = max(1, min(k, len(train_z)))
    knn = KNeighborsClassifier(n_neighbors=effective_k)
    knn.fit(train_z, train_y)
    results["knn_train_acc"] = float(accuracy_score(train_y, knn.predict(train_z)))
    results["knn_eval_acc"] = float(accuracy_score(eval_y, knn.predict(eval_z)))

    if include_linear_probe and len(np.unique(train_y)) > 1:
        try:
            clf = LogisticRegression(max_iter=1000, random_state=42)
            clf.fit(train_z, train_y)
            results["linear_probe_eval_acc"] = float(
                accuracy_score(eval_y, clf.predict(eval_z))
            )
        except Exception:
            results["linear_probe_eval_acc"] = float("nan")
    return results


def evaluate_clustering(
    latents: np.ndarray,
    labels: np.ndarray,
    n_clusters: int = 3,
    seed: int = 42,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Run K-Means and compute ARI, NMI, Clustering Accuracy, Silhouette, and Orthogonality."""
    effective_k = min(n_clusters, len(latents))
    kmeans = KMeans(n_clusters=effective_k, random_state=seed, n_init=10)
    cluster_ids = kmeans.fit_predict(latents)

    ari = float(adjusted_rand_score(labels, cluster_ids))
    nmi = float(normalized_mutual_info_score(labels, cluster_ids))
    cluster_acc = compute_clustering_accuracy(labels, cluster_ids)

    sil_true = float("nan")
    sil_kmeans = float("nan")
    if len(latents) > len(np.unique(labels)) > 1:
        try:
            sil_true = float(silhouette_score(latents, labels))
        except Exception:
            pass
    if len(latents) > len(np.unique(cluster_ids)) > 1:
        try:
            sil_kmeans = float(silhouette_score(latents, cluster_ids))
        except Exception:
            pass

    mean_offdiag_corr = compute_off_diagonal_correlation(latents)

    metrics = {
        "kmeans_ari": round(ari, 4),
        "kmeans_nmi": round(nmi, 4),
        "kmeans_cluster_acc": round(cluster_acc, 4),
        "silhouette_true_labels": round(sil_true, 4) if not math.isnan(sil_true) else None,
        "silhouette_kmeans": round(sil_kmeans, 4) if not math.isnan(sil_kmeans) else None,
        "mean_abs_offdiag_corr": round(mean_offdiag_corr, 4),
    }
    return metrics, cluster_ids


def extract_latents_and_reconstruction_metrics(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Run one pass over a DataLoader to extract latents, labels, and standardized recon metrics."""
    was_training = model.training
    model.eval()

    all_z: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    total_mse = 0.0
    total_mae = 0.0
    total_ssim = 0.0
    total_samples = 0

    with torch.no_grad():
        for images, labels, _ in dataloader:
            images = images.to(device)
            recons, z = model(images)
            recons_clamped = recons.clamp(0.0, 1.0)
            bs = images.size(0)

            mse_batch = F.mse_loss(recons_clamped, images, reduction="mean").item()
            mae_batch = F.l1_loss(recons_clamped, images, reduction="mean").item()
            ssim_batch = compute_batch_ssim(recons_clamped, images)

            total_mse += mse_batch * bs
            total_mae += mae_batch * bs
            total_ssim += ssim_batch * bs
            total_samples += bs

            all_z.append(z.detach().cpu().numpy())
            all_y.append(labels.detach().cpu().numpy())

    if was_training:
        model.train()

    avg_mse = total_mse / max(total_samples, 1)
    avg_mae = total_mae / max(total_samples, 1)
    avg_ssim = total_ssim / max(total_samples, 1)
    psnr = compute_psnr_from_mse(avg_mse)

    metrics = {
        "recon_mse": round(avg_mse, 6),
        "recon_rmse": round(math.sqrt(avg_mse), 6),
        "recon_mae": round(avg_mae, 6),
        "recon_psnr_db": round(psnr, 4),
        "recon_ssim": round(avg_ssim, 4),
    }
    return np.vstack(all_z), np.concatenate(all_y), metrics
