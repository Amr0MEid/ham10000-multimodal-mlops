"""PyTorch dataset pairing HAM10000 images with preprocessed tabular features."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

NO_LABEL = -1
CLASS_WEIGHT_STRATEGIES = ("inverse_freq", "inverse_sqrt_freq", "effective_num")


class MultimodalDataset(Dataset):
    """Returns ``(image, tabular, label)`` per row of a split DataFrame.

    * image:   ``float32`` tensor ``(3, H, W)`` produced by ``transform``
    * tabular: ``float32`` tensor ``(D_tab,)`` = ``tabular_features[idx]``
    * label:   ``int64`` scalar tensor (``-1`` if the DataFrame has no label column)

    With ``return_metadata=True`` a 4th element ``{"image_id": str, "index": int}`` is
    returned (default ``collate`` turns it into lists/tensors) for evaluation/error analysis.

    Row ``i`` of ``df`` must correspond to row ``i`` of ``tabular_features`` (i.e. both
    produced from the same DataFrame in the same order).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        tabular_features: np.ndarray,
        transform: Callable[..., dict[str, Any]] | None = None,
        *,
        image_col: str = "image_path",
        label_col: str = "label",
        id_col: str = "image_id",
        image_root: str | Path | None = None,
        return_metadata: bool = False,
    ) -> None:
        if image_col not in df.columns:
            raise KeyError(f"DataFrame is missing image column {image_col!r}")
        features = np.asarray(tabular_features)
        if features.ndim != 2:
            raise ValueError(f"tabular_features must be 2-D (N, D), got shape {features.shape}")
        if len(features) != len(df):
            raise ValueError(
                f"Length mismatch: {len(df)} rows in df vs {len(features)} tabular rows"
            )
        features = np.ascontiguousarray(features, dtype=np.float32)
        if not np.isfinite(features).all():
            raise ValueError("tabular_features contains NaN/inf values")

        root = Path(image_root) if image_root is not None else None
        self.image_paths: list[Path] = [
            (root / p if root is not None and not Path(p).is_absolute() else Path(p))
            for p in df[image_col].astype(str)
        ]
        self.image_ids: list[str] = (
            df[id_col].astype(str).tolist()
            if id_col in df.columns
            else [p.stem for p in self.image_paths]
        )
        if label_col in df.columns:
            self.labels = df[label_col].to_numpy(dtype=np.int64)
        else:
            self.labels = np.full(len(df), NO_LABEL, dtype=np.int64)

        self.tabular = features
        self.transform = transform
        self.return_metadata = return_metadata

    @property
    def tabular_dim(self) -> int:
        return int(self.tabular.shape[1])

    def __len__(self) -> int:
        return len(self.image_paths)

    def load_image(self, idx: int) -> np.ndarray:
        """Load image ``idx`` as an RGB ``uint8`` array ``(H, W, 3)``."""
        with Image.open(self.image_paths[idx]) as im:
            # np.array (not asarray): PIL buffers are read-only; torch needs writable memory.
            return np.array(im.convert("RGB"), dtype=np.uint8)

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        if self.transform is not None:
            out = self.transform(image=image)["image"]
            tensor = out if isinstance(out, torch.Tensor) else torch.from_numpy(np.asarray(out))
        else:
            tensor = torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0)
        if tensor.ndim == 3 and tensor.shape[0] != 3 and tensor.shape[-1] == 3:
            tensor = tensor.permute(2, 0, 1)  # HWC -> CHW if transform lacked ToTensorV2
        return tensor.contiguous().to(torch.float32)

    def __getitem__(self, idx: int):
        image = self._to_tensor(self.load_image(idx))
        tabular = torch.from_numpy(self.tabular[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.int64)
        if self.return_metadata:
            return image, tabular, label, {"image_id": self.image_ids[idx], "index": idx}
        return image, tabular, label


def compute_class_weights(
    labels: Sequence[int] | np.ndarray | torch.Tensor,
    num_classes: int = 7,
    strategy: str = "inverse_freq",
    beta: float = 0.999,
    normalize: bool = True,
) -> torch.Tensor:
    """Per-class loss weights for imbalanced HAM10000 (``nv`` ~67% vs ``df`` ~1%).

    Args:
        labels: integer labels in ``[0, num_classes)`` (typically the TRAIN split).
        strategy: ``inverse_freq`` (N / (C * n_c)), ``inverse_sqrt_freq`` (1/sqrt(n_c)),
            or ``effective_num`` ((1 - beta) / (1 - beta**n_c), Cui et al. 2019).
        normalize: rescale so weights average to 1 (keeps the loss scale stable).

    Returns:
        ``float32`` tensor of shape ``(num_classes,)``, all finite and > 0. Classes absent
        from ``labels`` are treated as having one sample (largest weight) instead of inf.
    """
    if strategy not in CLASS_WEIGHT_STRATEGIES:
        raise ValueError(f"strategy must be one of {CLASS_WEIGHT_STRATEGIES}, got {strategy!r}")
    arr = (
        labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
    ).astype(np.int64).ravel()
    if arr.size == 0:
        raise ValueError("labels is empty")
    if arr.min() < 0 or arr.max() >= num_classes:
        raise ValueError(f"labels must be in [0, {num_classes}), got [{arr.min()}, {arr.max()}]")

    counts = np.maximum(np.bincount(arr, minlength=num_classes).astype(np.float64), 1.0)
    if strategy == "inverse_freq":
        weights = counts.sum() / (num_classes * counts)
    elif strategy == "inverse_sqrt_freq":
        weights = 1.0 / np.sqrt(counts)
    else:
        if not 0.0 < beta < 1.0:
            raise ValueError(f"beta must be in (0, 1), got {beta}")
        weights = (1.0 - beta) / (1.0 - np.power(beta, counts))

    if normalize:
        weights = weights * num_classes / weights.sum()
    return torch.as_tensor(weights, dtype=torch.float32)
