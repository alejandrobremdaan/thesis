"""Shared dataset loader, deterministic stratified splits, and image preprocessing."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from common.reproducibility import make_generator, seed_worker

PLAYGROUND_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PLAYGROUND_ROOT / "shape_dataset"
DEFAULT_IMAGE_SIZE = (128, 128)

CLASS_MAP: Dict[str, int] = {"circle": 0, "square": 1, "triangle": 2}
IDX_TO_CLASS: Dict[int, str] = {v: k for k, v in CLASS_MAP.items()}
CLASS_COLORS: Dict[int, str] = {0: "#FF6B6B", 1: "#4D96FF", 2: "#6BCB77"}
CLUSTER_COLORS: List[str] = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#F0E442"]

_RESAMPLE_BILINEAR = (
    Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
)


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert an RGB PIL Image to a float32 tensor of shape (3, H, W) in [0, 1]."""
    arr = np.asarray(image, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] > 3:
        arr = arr[:, :, :3]
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def default_image_transform(
    image: Image.Image, image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE
) -> torch.Tensor:
    """Ensure RGB mode, resize to target resolution if needed, and convert to tensor."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    if image.size != image_size:
        image = image.resize(image_size, _RESAMPLE_BILINEAR)
    return pil_to_tensor(image)


def preprocess_external_image(
    image_path: Union[str, Path],
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> Tuple[torch.Tensor, Image.Image]:
    """Load any external image (any format/mode/size) as a (1, 3, H, W) tensor and PIL RGB."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    pil_img = Image.open(path).convert("RGB")
    if pil_img.size != image_size:
        pil_img = pil_img.resize(image_size, _RESAMPLE_BILINEAR)
    tensor = pil_to_tensor(pil_img).unsqueeze(0)
    return tensor, pil_img


class AnnotatedShapeDataset(Dataset):
    """Unified dataset loader backed by shape_dataset/labels.csv."""

    def __init__(
        self,
        root_dir: Union[str, Path] = DEFAULT_DATASET_DIR,
        csv_file: str = "labels.csv",
        image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.csv_path = self.root_dir / csv_file
        self.image_size = image_size
        self.transform = transform
        self.class_map = dict(CLASS_MAP)
        self.data: List[Dict] = []

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Dataset metadata CSV not found at {self.csv_path}. "
                f"Expected shape_dataset with circle/, square/, triangle/ and labels.csv."
            )

        with self.csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        # Deterministic ordering by (class, filename) so splits are invariant to CSV row order
        rows.sort(key=lambda r: (r["class"].strip().lower(), r["filename"].strip()))

        for row in rows:
            cls_name = row["class"].strip().lower()
            if cls_name not in self.class_map:
                raise ValueError(f"Unknown class '{cls_name}' in {self.csv_path}")
            filename = row["filename"].strip()
            filepath = self.root_dir / cls_name / filename

            x_norm = float(row.get("x", 0.0) or 0.0) / float(image_size[0])
            y_norm = float(row.get("y", 0.0) or 0.0) / float(image_size[1])
            scale_norm = float(row.get("scale", 0.0) or 0.0) / float(image_size[0])
            rot_norm = float(row.get("rotation", 0.0) or 0.0) / 360.0

            self.data.append(
                {
                    "path": filepath,
                    "filename": filename,
                    "class_name": cls_name,
                    "class_idx": self.class_map[cls_name],
                    "reg_targets": torch.tensor(
                        [x_norm, y_norm, scale_norm, rot_norm], dtype=torch.float32
                    ),
                }
            )

        if not self.data:
            raise RuntimeError(f"No samples found in {self.csv_path}")

    @property
    def targets(self) -> np.ndarray:
        return np.array([item["class_idx"] for item in self.data], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, torch.Tensor]:
        item = self.data[idx]
        with Image.open(item["path"]) as img:
            rgb = img.convert("RGB")
            if self.transform is not None:
                tensor = self.transform(rgb)
            else:
                tensor = default_image_transform(rgb, self.image_size)
        return tensor, item["class_idx"], item["reg_targets"]


def get_dataset_splits(
    root_dir: Union[str, Path] = DEFAULT_DATASET_DIR,
    csv_file: str = "labels.csv",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> Tuple[AnnotatedShapeDataset, Subset, Subset, Subset, Dict[str, List[int]]]:
    """Build deterministic stratified train/val/test subsets shared across all models."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")

    full_dataset = AnnotatedShapeDataset(
        root_dir=root_dir, csv_file=csv_file, image_size=image_size
    )
    indices = np.arange(len(full_dataset))
    labels = full_dataset.targets

    # Stratified split when each class has enough samples; otherwise fallback gracefully
    _, counts = np.unique(labels, return_counts=True)
    can_stratify = len(counts) > 1 and int(counts.min()) >= 3

    temp_ratio = val_ratio + test_ratio
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=temp_ratio,
        random_state=seed,
        stratify=labels if can_stratify else None,
    )

    temp_labels = labels[temp_idx]
    _, temp_counts = np.unique(temp_labels, return_counts=True)
    can_stratify_temp = len(temp_counts) > 1 and int(temp_counts.min()) >= 2
    relative_test_ratio = test_ratio / temp_ratio

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=temp_labels if can_stratify_temp else None,
    )

    train_idx_list = sorted(train_idx.tolist())
    val_idx_list = sorted(val_idx.tolist())
    test_idx_list = sorted(test_idx.tolist())

    split_indices = {
        "train": train_idx_list,
        "val": val_idx_list,
        "test": test_idx_list,
    }
    return (
        full_dataset,
        Subset(full_dataset, train_idx_list),
        Subset(full_dataset, val_idx_list),
        Subset(full_dataset, test_idx_list),
        split_indices,
    )


def create_dataloaders(
    root_dir: Union[str, Path] = DEFAULT_DATASET_DIR,
    csv_file: str = "labels.csv",
    batch_size: int = 64,
    seed: int = 42,
    num_workers: int = 0,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Dict[str, object]:
    """Create reproducible DataLoaders for train, val, and test splits."""
    full_ds, train_ds, val_ds, test_ds, split_indices = get_dataset_splits(
        root_dir=root_dir,
        csv_file=csv_file,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=make_generator(seed),
        pin_memory=pin_memory,
    )
    train_eval_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return {
        "full_dataset": full_ds,
        "train_dataset": train_ds,
        "val_dataset": val_ds,
        "test_dataset": test_ds,
        "split_indices": split_indices,
        "train_loader": train_loader,
        "train_eval_loader": train_eval_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
    }
