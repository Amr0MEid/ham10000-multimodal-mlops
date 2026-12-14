"""Model construction from config + ``weights_only``-safe checkpoint save/load."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.models.baselines import ImageOnlyConvNeXt
from src.models.multimodal import DEFAULT_BACKBONE, MultimodalLesionNet

TORCH_MODEL_TYPES: tuple[str, ...] = ("multimodal", "image_only")
MODEL_TYPES: tuple[str, ...] = (*TORCH_MODEL_TYPES, "tabular_lgbm")
CHECKPOINT_FORMAT_VERSION = 1


def model_kwargs_from_config(
    model_type: str,
    cfg: Mapping[str, Any],
    num_tabular_features: int,
    pretrained: bool | None = None,
) -> dict[str, Any]:
    """Constructor kwargs (plain JSON types) for ``model_type`` from ``train_config``."""
    m = dict(cfg.get("model", {}) or {})
    num_classes = int(m.get("num_classes", 7))
    if model_type == "multimodal":
        return {
            "num_tabular_features": int(num_tabular_features),
            "num_classes": num_classes,
            "backbone": str(m.get("backbone", DEFAULT_BACKBONE)),
            "pretrained": bool(m.get("pretrained", False)) if pretrained is None else pretrained,
            "fusion_dim": int(m.get("fusion_dim", 256)),
            "tab_hidden_dim": int(m.get("tab_hidden_dim", 64)),
            "tab_out_dim": int(m.get("tab_out_dim", 32)),
            "dropout": float(m.get("dropout", 0.3)),
            "drop_path_rate": float(m.get("drop_path_rate", 0.0)),
        }
    if model_type == "image_only":
        b = dict((cfg.get("baseline", {}) or {}).get("image_only", {}) or {})
        return {
            "num_classes": num_classes,
            "backbone": str(b.get("backbone", m.get("backbone", DEFAULT_BACKBONE))),
            "pretrained": bool(b.get("pretrained", m.get("pretrained", False)))
            if pretrained is None
            else pretrained,
            "dropout": float(b.get("dropout", m.get("dropout", 0.3))),
            "drop_path_rate": float(b.get("drop_path_rate", m.get("drop_path_rate", 0.0))),
        }
    raise ValueError(f"Not a torch model type: {model_type!r} (expected {TORCH_MODEL_TYPES})")


def build_torch_model(model_type: str, model_kwargs: Mapping[str, Any]) -> nn.Module:
    if model_type == "multimodal":
        return MultimodalLesionNet(**model_kwargs)
    if model_type == "image_only":
        return ImageOnlyConvNeXt(**model_kwargs)
    raise ValueError(f"Not a torch model type: {model_type!r} (expected {TORCH_MODEL_TYPES})")


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    model_type: str,
    model_kwargs: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save a checkpoint loadable with ``torch.load(..., weights_only=True)``.

    Only tensors and plain Python containers/scalars are stored (no pickled classes).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "model_type": model_type,
            "model_kwargs": dict(model_kwargs),
            "state_dict": state,
            "metadata": dict(metadata or {}),
        },
        path,
    )
    return path


def load_checkpoint(
    path: str | Path, map_location: str | torch.device = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the model from a checkpoint (never downloads pretrained weights).

    Returns ``(model.eval(), checkpoint_dict)``.
    """
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=True)
    kwargs = {**ckpt["model_kwargs"], "pretrained": False}  # weights come from state_dict
    model = build_torch_model(ckpt["model_type"], kwargs)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(map_location).eval(), ckpt
