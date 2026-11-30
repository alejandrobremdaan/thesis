# Autoencoder Architecture Evaluation & Standardization Specification

This document defines the mandatory requirements, shared standards, evaluation metrics, and verification checklist that **every** autoencoder model folder (`aXX*`) inside `tensorflow_playground/` must satisfy before cross-model comparison.

---

## 1. Project Structure & Environment

* **Workspace Root:** `tensorflow_playground/`
* **Python Environment:** All scripts must execute cleanly inside the Python `venv` located in `tensorflow_playground/`.
* **Shared Dataset:** `tensorflow_playground/shape_dataset/`
  * Subdirectories: `circle/`, `square/`, `triangle/`
  * Metadata file: `labels.csv`
* **Path Independence:** Every script must resolve paths relative to `Path(__file__).resolve()` (never hardcoded relative strings like `"shape_dataset"` or `"../shape_dataset"` that break depending on the current working directory).
* **Standardized Layout:**

```text
tensorflow_playground/
├── venv/
├── REQUIREMENTS_SPEC.md
├── compare_models.py                  # Aggregates all aXX*/outputs/metrics.json
├── shape_dataset/
│   ├── labels.csv
│   ├── circle/
│   ├── square/
│   └── triangle/
├── common/                            # Shared utilities used by all aXX* models
│   ├── __init__.py
│   ├── reproducibility.py             # Seeding, cuDNN determinism, RNG capture
│   ├── dataset.py                     # Shared CSV dataset, fixed splits, external image loader
│   ├── checkpointing.py               # Stateful checkpoint save/load & resume logic
│   ├── metrics.py                     # Resource profiling, FLOPs, latency, MSE/PSNR/SSIM, clustering
│   └── visualization.py               # Loss/accuracy curves, PCA clusters, cluster evolution plots
└── aXX_<model_name>/                  # Standard per-model folder structure
    ├── model.py                       # Architecture definition only (encode, decode, forward)
    ├── train.py                       # Training, validation, checkpointing, metric logging
    ├── infer.py                       # Inference on any arbitrary user-supplied image
    ├── cluster.py                     # Held-out test set clustering & PCA visualization
    ├── explore.py                     # Interactive latent space explorer (UI sliders)
    └── outputs/                       # Generated artifacts (never written to workspace root)
        ├── best_checkpoint.pth        # Stateful best validation checkpoint
        ├── last_checkpoint.pth        # Stateful latest epoch checkpoint (for resuming)
        ├── metrics.json               # Complete resource, complexity, & quality report
        ├── training_history.csv       # Per-epoch metrics table
        ├── latent_evolution.npz       # Saved latent snapshots across epochs
        ├── training_dynamics.png      # Loss, MSE, and classification accuracy curves
        ├── latent_cluster_evolution.png # Multi-epoch cluster formation grid
        └── cluster_visualization.png  # Final test-set cluster & diagnostic plots
```

---

## 2. Dataset & Evaluation Protocol

1. **Single Source of Truth:** Every model must load data exclusively through `common/dataset.py` using `shape_dataset/labels.csv`.
2. **Deterministic Stratified Splits:** All models must use the exact same fixed-seed split so comparisons are strictly apples-to-apples:
   * **Train:** 70%
   * **Validation:** 15% (used for learning rate scheduling, early stopping, and best checkpoint selection)
   * **Test:** 15% (strictly held out; used only for final evaluation, clustering metrics, inference benchmarking, and visualization)
3. **Standard Input Format:** RGB images resized/verified to `128x128`, scaled to `[0.0, 1.0]` tensor range (`float32` by default).
4. **No Data Leakage:** Final clustering metrics, test reconstruction error, and evaluation plots must default to the held-out **Test** split (an optional `--split all` flag may be provided for inspection, clearly labeled on the plot).

---

## 3. Core Functional Requirements (Per Model)

### 3.1 Uniform Model Interface (`model.py`)
Every autoencoder class must expose:
* `encode(x) -> z` (returns the primary latent representation tensor)
* `decode(z) -> recon` (reconstructs an image tensor in `[0, 1]`)
* `forward(x)` (returns `(recon, z)` or a documented dict/tuple compatible with shared evaluators)
* Exposed `latent_dim` attribute.

### 3.2 Arbitrary Image Inference (`infer.py`)
* Must accept **any** user-supplied image via CLI argument (e.g., `--image path/to/file.png`) or an interactive file dialog if omitted.
* Must safely preprocess arbitrary images regardless of original format/size: convert to `RGB`, resize to `128x128`, convert to tensor.
* Must output:
  * Reconstructed image alongside original image (displayed and optionally saved via `--output`).
  * Extracted latent vector `z`.
  * Single-image reconstruction MSE & PSNR.
  * Measured single-image inference latency (ms).

### 3.3 Cluster Visualization (`cluster.py`)
* Evaluates on the held-out **Test** split by default.
* Deterministic class-to-color mapping across all models (`circle`, `square`, `triangle`).
* Plots at minimum:
  1. 2D PCA projection colored by **True Shape Labels** (displaying explained variance ratio on axes).
  2. 2D PCA projection colored by **Unsupervised K-Means ($K=3$) Cluster Assignments**.
  3. Any model-specific diagnostic plots (e.g., Latent Absolute Correlation Matrix for `a10_model_v_ortho`).
* Computes and records quantitative clustering metrics into `metrics.json`:
  * Silhouette Score
  * Adjusted Rand Index (ARI)
  * Normalized Mutual Information (NMI)
  * K-Means Clustering Accuracy (via Hungarian matching)

### 3.4 Interactive Latent Space Exploration (`explore.py`)
* Interactive Matplotlib GUI with sliders for every latent dimension.
* **Dynamic Slider Bounds:** Bounds for each dimension `z[i]` must be computed automatically from the test set's encoded latent distribution (e.g., $[\min(z_i) - 10\%, \max(z_i) + 10\%]$ or $\mu_i \pm 3\sigma_i$) so encoded values are never clipped.
* **Scalable Layout:** Supports arbitrary latent dimensions (e.g., 1 column for $\le 8$ dims, 2 columns for $9\text{--}16$ dims, paginated/scrollable for $>16$ dims).
* **Interactive Controls:**
  * `Load Random Test Image` button
  * `Load External Image...` button (file picker supporting any image)
  * `Reset Latent (0)` button

---

## 4. Required Metrics & Tracking

All metrics below must be automatically measured during `train.py` (and updated by `cluster.py`) and persisted in `outputs/metrics.json` and `outputs/training_history.csv`.

### 4.1 Computational Cost
* **FLOPs & MACs:** Theoretical floating-point operations (`FLOPs`) and multiply-accumulate operations (`MACs`) per single forward pass (`1x3x128x128`), measured via PyTorch's `FlopCounterMode` (or `thop` fallback). Separate counts for `encode()` and `decode()` if available.
* **Training Time:**
  * Total wall-clock training time (seconds)
  * Average time per epoch (seconds)
* **Hardware & Software Context:** CPU model, logical core count, GPU device name (or CPU-only), PyTorch version, CUDA/cuDNN version.

### 4.2 Memory Footprint & Model Size
* **Static Model Size:**
  * Checkpoint file size on disk (MB) for both weights-only and full stateful checkpoint.
  * Theoretical parameter + buffer memory footprint in RAM/VRAM (MB).
* **Parameter Count:**
  * Total parameters
  * Trainable parameters
  * Non-trainable parameters (e.g., frozen layers / buffers)
* **Representation Type:**
  * Parameter precision / `dtype` (e.g., `torch.float32`, `torch.float16`, `torch.bfloat16`, quantized `int8`)
  * Latent space dimensionality (`latent_dim`), latent shape, and compression ratio relative to raw input ($3 \times 128 \times 128 = 49{,}152$ values).

### 4.3 Runtime Resource Utilization
* **VRAM Peak (MB):**
  * Peak allocated and peak reserved GPU memory during training (`torch.cuda.max_memory_allocated()`, `torch.cuda.max_memory_reserved()`), reset via `torch.cuda.reset_peak_memory_stats()` prior to measurement. Recorded as `null` when running on CPU.
  * Peak GPU memory during inference (single-image and batched).
* **RAM Peak (MB):**
  * Peak process resident memory (RSS / peak working set) during training and during inference, measured via `psutil` (and OS peak memory stats).
* **Inference Latency (ms per inference):**
  * Measured at `batch_size = 1` with explicit warm-up passes (e.g., 20 warm-up runs) and `torch.cuda.synchronize()` before/after high-resolution `time.perf_counter()` timing over $N \ge 100$ iterations.
  * Recorded statistics: mean, standard deviation, median (p50), and p95 latency in milliseconds.
* **Throughput (images/second):**
  * Batched inference throughput (e.g., `batch_size = 64`) in images/sec (where applicable).
  * Training throughput in samples/sec.

### 4.4 Standardized Reconstruction Quality (Held-Out Test Set)
Because different architectures train with different loss functions (e.g., MSE vs. BCE + Orthogonality Penalty), every model must be evaluated on the exact same held-out test set using common metrics:
* Test Reconstruction MSE (Mean Squared Error)
* Test Reconstruction MAE (L1 Error)
* Test PSNR (Peak Signal-to-Noise Ratio, dB)
* Test SSIM (Structural Similarity Index, if `scikit-image` is available or via pure PyTorch implementation)

### 4.5 Training Dynamics & Visualization
Tracked at **every epoch** in `outputs/training_history.csv` and plotted in `outputs/training_dynamics.png`:
1. **Loss Curves:** Training total loss and validation total loss vs. Epoch (plus any model-specific auxiliary loss terms such as covariance/KL penalty).
2. **Reconstruction MSE vs. Epoch:** Training MSE and Validation MSE computed strictly in pixel space (`[0, 1]`) at every epoch for *all* models—even those optimizing BCE or composite objectives.
3. **Classification Accuracy vs. Epoch:**
   * **Standardized Latent Classification Accuracy (Mandatory for all models):** At each epoch, evaluate how linearly/locally separable the learned latent space `z` is by fitting a deterministic probe (e.g., `k-NN` with $k=5$ or a lightweight linear probe) on training latent vectors and computing classification accuracy on the validation set (`circle` / `square` / `triangle`).
   * **Native Classification Accuracy (If applicable):** If an architecture includes a built-in supervised classification head, also log its train/val classification accuracy vs. Epoch.
4. **Latent Cluster Evolution:**
   * Capture validation/test latent representations `z` and labels at scheduled epochs (e.g., Epoch 1, every $K$ epochs, and the final epoch; configurable via CLI).
   * Save raw snapshots to `outputs/latent_evolution.npz`.
   * Render a multi-panel evolution plot (`outputs/latent_cluster_evolution.png`) showing 2D PCA projections of the latent clusters evolving across epochs (with consistent colors and epoch/MSE/accuracy annotations on each subplot). Optionally export an animated GIF (`outputs/latent_cluster_evolution.gif`).

---

## 5. Reproducibility & Checkpointing

### 5.1 Determinism Protocol (`common/reproducibility.py`)
Every training, evaluation, and clustering script must call a single `set_deterministic(seed=42)` initializer at startup that enforces:
* `os.environ["PYTHONHASHSEED"] = str(seed)`
* `random.seed(seed)`
* `np.random.seed(seed)`
* `torch.manual_seed(seed)`
* `torch.cuda.manual_seed(seed)`
* `torch.cuda.manual_seed_all(seed)`
* `torch.backends.cudnn.deterministic = True`
* `torch.backends.cudnn.benchmark = False`
* `torch.use_deterministic_algorithms(True, warn_only=True)` (with `CUBLAS_WORKSPACE_CONFIG=:4096:8` set when on CUDA)
* Deterministic `DataLoader` shuffling via an explicit `torch.Generator().manual_seed(seed)` and a deterministic `worker_init_fn`.

### 5.2 Stateful Checkpointing (`common/checkpointing.py`)
Training must **not** save raw `model.state_dict()` alone. Every checkpoint (`best_checkpoint.pth`, `last_checkpoint.pth`) must store a complete stateful dictionary:

```python
checkpoint = {
    "epoch": epoch,
    "model_name": model_name,
    "model_config": model_config,               # e.g., {"latent_dim": 8, ...}
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
    "best_val_loss": best_val_loss,
    "best_val_mse": best_val_mse,
    "seed": seed,
    "rng_states": {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    },
    "history": history_dict,                    # All epoch metrics recorded up to this epoch
}
```

* **Resumability:** `train.py` must support `--resume path/to/last_checkpoint.pth` to restore weights, optimizer momentum/variance buffers, scheduler state, RNG states, and epoch history seamlessly.
* **Safe Inference Loading:** `infer.py`, `cluster.py`, and `explore.py` must extract `checkpoint["model_state_dict"]` cleanly via the shared loader (while retaining backward compatibility if a legacy raw `state_dict` file is encountered).
* **PyTorch Version Safety:** Remove deprecated arguments (such as `verbose=True` in `ReduceLROnPlateau`).

---

## 6. Cross-Model Comparison (`compare_models.py`)

A root-level script (`tensorflow_playground/compare_models.py`) will automatically discover every `aXX*/outputs/metrics.json` file and generate:
* A sorted summary table (console + `model_comparison.csv` + `model_comparison.md`) comparing all architectures across:
  * Parameter count, Static size (MB), FLOPs/MACs, Precision (`dtype`), Latent dim
  * Training time, Peak VRAM, Peak RAM
  * Inference Latency (ms), Throughput (img/s)
  * Test MSE, Test PSNR, Test SSIM
  * Latent Classification Accuracy, Silhouette Score, ARI, NMI
* Comparative multi-model charts (e.g., Reconstruction MSE vs. Inference Latency Pareto front, Parameter Count vs. Clustering Score, overlaid MSE/Accuracy curves).

---

## 7. Pre-Modification Compliance Checklist

Before marking any `aXX*` folder as **Verified & Compliant**, confirm every item below:

| Requirement | `a01` Status | `a10_model_v_ortho` Status | Target State |
| :--- | :---: | :---: | :---: |
| Uses `common/dataset.py` & `shape_dataset/labels.csv` | [ ] | [ ] | Fixed 70/15/15 split, CWD-safe paths |
| Separated `model.py` (`encode`, `decode`, `forward`) | [ ] | [ ] | Clean, reusable architecture module |
| Full determinism (`random`, `numpy`, `torch`, `cudnn`) | [ ] | [ ] | Enforced via `set_deterministic(42)` |
| Stateful checkpointing + `--resume` support | [ ] | [ ] | `best_checkpoint.pth` & `last_checkpoint.pth` |
| Computational cost logged (FLOPs/MACs, train time) | [ ] | [ ] | Saved in `outputs/metrics.json` |
| Memory footprint logged (size MB, params, dtype) | [ ] | [ ] | Saved in `outputs/metrics.json` |
| Runtime resources logged (VRAM/RAM peak, latency, throughput) | [ ] | [ ] | Saved in `outputs/metrics.json` |
| Training dynamics logged & plotted (Loss, MSE, Class Acc vs Epoch) | [ ] | [ ] | `training_history.csv` + `training_dynamics.png` |
| Latent cluster evolution recorded & plotted | [ ] | [ ] | `latent_evolution.npz` + `latent_cluster_evolution.png` |
| Arbitrary external image inference (`infer.py`) | [ ] | [ ] | CLI + file picker, resize/RGB, latency & MSE |
| Held-out test clustering & metrics (`cluster.py`) | [ ] | [ ] | Fixed colors, True vs K-Means, ARI/NMI/Silhouette |
| Interactive latent explorer (`explore.py`) | [ ] | [ ] | Dynamic bounds, multi-column sliders, external load |
| Compatible with `compare_models.py` | [ ] | [ ] | Auto-discovered via `outputs/metrics.json` |