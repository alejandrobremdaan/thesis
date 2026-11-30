"""Reproducibility controls and stateful checkpoint management."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch and configure cuDNN determinism."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic

    if deterministic:
        try:
            # warn_only=True avoids hard crashes on ops (e.g. some ConvTranspose2d
            # backward kernels) that lack deterministic GPU implementations.
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def seed_worker(worker_id: int) -> None:
    """Deterministic worker init function for PyTorch DataLoaders."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int = 42) -> torch.Generator:
    """Create a seeded torch.Generator for reproducible DataLoader shuffling."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def capture_rng_state() -> Dict[str, Any]:
    """Snapshot RNG states across Python, NumPy, CPU Torch, and CUDA/ROCm."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    """Restore RNG states saved by capture_rng_state()."""
    if not state:
        return
    if "python" in state and state["python"] is not None:
        random.setstate(state["python"])
    if "numpy" in state and state["numpy"] is not None:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state and state["torch_cpu"] is not None:
        cpu_state = state["torch_cpu"]
        if not isinstance(cpu_state, torch.ByteTensor):
            cpu_state = torch.tensor(cpu_state, dtype=torch.uint8)
        torch.set_rng_state(cpu_state)
    if (
        torch.cuda.is_available()
        and "torch_cuda" in state
        and state["torch_cuda"] is not None
    ):
        try:
            cuda_states = [
                s if isinstance(s, torch.ByteTensor) else torch.tensor(s, dtype=torch.uint8)
                for s in state["torch_cuda"]
            ]
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)
        except Exception:
            pass


def save_checkpoint(
    filepath: Union[str, Path],
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    best_val_loss: float,
    history: list,
    config: Dict[str, Any],
    scheduler: Optional[Any] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a complete, stateful training checkpoint for exact resumption."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_val_loss": float(best_val_loss),
        "history": history,
        "config": config,
        "rng_state": capture_rng_state(),
        "extra": extra or {},
    }
    torch.save(payload, path)
    return path


def load_checkpoint(
    filepath: Union[str, Path],
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: Union[str, torch.device] = "cpu",
    restore_rng: bool = False,
) -> Dict[str, Any]:
    """Load a stateful checkpoint and optionally restore optimizer, scheduler, and RNG states."""
    path = Path(filepath)
    # Full checkpoints include RNG tuples/dicts so weights_only must be False.
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if restore_rng:
            restore_rng_state(ckpt.get("rng_state"))
        return ckpt

    # Fallback if a raw state_dict was supplied
    model.load_state_dict(ckpt)
    return {
        "epoch": 0,
        "best_val_loss": float("inf"),
        "history": [],
        "config": {},
        "extra": {},
    }


def load_model_weights(
    model: torch.nn.Module,
    model_dir: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    weights_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Load best model weights safely, preferring pure state_dict (weights_only=True)."""
    model_dir = Path(model_dir)
    candidates = []
    if weights_path is not None:
        candidates.append(Path(weights_path))
    else:
        candidates.extend([
            model_dir / "best_weights.pth",
            model_dir / "checkpoint_best.pth",
            model_dir / "checkpoint_latest.pth",
        ])

    chosen = next((p for p in candidates if p.exists()), None)
    if chosen is None:
        searched = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(
            f"No trained weights found. Checked: {searched}. Run train.py first."
        )

    try:
        state = torch.load(chosen, map_location=device, weights_only=True)
    except Exception:
        try:
            state = torch.load(chosen, map_location=device, weights_only=False)
        except TypeError:
            state = torch.load(chosen, map_location=device)

    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)

    return chosen
