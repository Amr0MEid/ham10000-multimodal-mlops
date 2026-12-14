"""Shared plumbing for training / evaluation / export: configs, seeding, devices,
split loading, DataLoaders and batched inference."""

from __future__ import annotations

import json
import logging
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.features.dataset import MultimodalDataset

logger = logging.getLogger(__name__)

DEFAULT_TRAIN_CONFIG = Path("configs/train_config.yaml")
DEFAULT_DATA_CONFIG = Path("configs/data_config.yaml")
REQUIRED_SPLIT_COLUMNS = ("image_id", "image_path", "label", "dx")


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _json_default(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray | torch.Tensor):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write JSON (handles numpy scalars/arrays, tensors and Paths)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def resolve_device(name: str | None = "auto") -> torch.device:
    name = (name or "auto").lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return torch.device(name)


def load_splits(
    data_dir: str | Path,
    splits: Sequence[str] = ("train", "val", "test"),
    image_root: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Load ``<split>.csv`` files produced by ``python -m src.data.split``.

    Relative ``image_path`` values are resolved against ``image_root`` (default: cwd,
    i.e. the repo root, which is how ``src.data.split`` writes them).
    """
    data_dir = Path(data_dir)
    out: dict[str, pd.DataFrame] = {}
    for split in dict.fromkeys(splits):
        path = data_dir / f"{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found. Create splits first: python -m src.data.split"
            )
        df = pd.read_csv(path)
        missing = [c for c in REQUIRED_SPLIT_COLUMNS if c not in df.columns]
        if missing:
            raise KeyError(f"{path} is missing columns {missing}")
        if image_root is not None:
            root = Path(image_root)
            df["image_path"] = [
                p if Path(p).is_absolute() else (root / p).as_posix() for p in df["image_path"]
            ]
        out[split] = df.reset_index(drop=True)
    return out


def make_loader(
    df: pd.DataFrame,
    features: np.ndarray,
    transform: Any,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    device: torch.device | None = None,
    seed: int = 42,
    return_metadata: bool = False,
) -> DataLoader:
    dataset = MultimodalDataset(df, features, transform, return_metadata=return_metadata)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=bool(device is not None and device.type == "cuda"),
        persistent_workers=num_workers > 0,
        generator=generator,
    )


@dataclass
class Predictions:
    logits: np.ndarray       # (N, C) float32
    labels: np.ndarray       # (N,) int64
    embeddings: np.ndarray   # (N, D) float32 (fused for multimodal, image emb for image-only)
    image_ids: list[str]


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device, amp: bool = False
) -> Predictions:
    """Batched inference via ``forward_with_aux``; CAM maps are discarded to save memory.

    The loader must be built with ``return_metadata=True`` and ``shuffle=False``.
    """
    model.eval()
    logits, labels, embs, ids = [], [], [], []
    for images, tabular, y, meta in loader:
        images = images.to(device, non_blocking=True)
        tabular = tabular.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out_logits, emb, _ = model.forward_with_aux(images, tabular)
        logits.append(out_logits.float().cpu())
        embs.append(emb.float().cpu())
        labels.append(y)
        ids.extend(meta["image_id"])
    return Predictions(
        logits=torch.cat(logits).numpy().astype(np.float32),
        labels=torch.cat(labels).numpy().astype(np.int64),
        embeddings=torch.cat(embs).numpy().astype(np.float32),
        image_ids=list(ids),
    )
