"""Feature / dataset settings loaded from ``train_config.yaml``, cross-checked
against ``data_config.yaml`` so image size, normalisation and tabular columns
can never silently diverge between data preparation and training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.data.config import DataConfig, load_data_config

DEFAULT_TRAIN_CONFIG_PATH = Path("configs/train_config.yaml")
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class AugmentationConfig:
    """Train-time augmentation parameters (defaults mirror ``train_config.yaml``)."""

    horizontal_flip_p: float = 0.5
    vertical_flip_p: float = 0.5
    random_rotate90_p: float = 0.5
    affine_p: float = 0.5
    rotate_limit: float = 20.0
    scale: tuple[float, float] = (0.9, 1.1)
    translate_percent: float = 0.05
    brightness_contrast_p: float = 0.5
    brightness_limit: float = 0.1
    contrast_limit: float = 0.1

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> AugmentationConfig:
        raw = raw or {}
        d = cls()
        aff = raw.get("affine", {}) or {}
        bc = raw.get("brightness_contrast", {}) or {}
        return cls(
            horizontal_flip_p=float(raw.get("horizontal_flip_p", d.horizontal_flip_p)),
            vertical_flip_p=float(raw.get("vertical_flip_p", d.vertical_flip_p)),
            random_rotate90_p=float(raw.get("random_rotate90_p", d.random_rotate90_p)),
            affine_p=float(aff.get("p", d.affine_p)),
            rotate_limit=float(aff.get("rotate_limit", d.rotate_limit)),
            scale=tuple(float(s) for s in aff.get("scale", d.scale)),  # type: ignore[arg-type]
            translate_percent=float(aff.get("translate_percent", d.translate_percent)),
            brightness_contrast_p=float(bc.get("p", d.brightness_contrast_p)),
            brightness_limit=float(bc.get("brightness_limit", d.brightness_limit)),
            contrast_limit=float(bc.get("contrast_limit", d.contrast_limit)),
        )


@dataclass(frozen=True)
class FeatureConfig:
    image_size: int = 224
    mean: tuple[float, ...] = IMAGENET_MEAN
    std: tuple[float, ...] = IMAGENET_STD
    batch_size: int = 32
    eval_batch_size: int = 64
    num_workers: int = 4
    pin_memory: bool = True
    numerical_cols: tuple[str, ...] = ("age",)
    categorical_cols: tuple[str, ...] = ("sex", "localization")
    add_missing_indicator: bool = True
    unknown_token: str = "unknown"
    preprocessor_filename: str = "tabular_preprocessor.joblib"
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)


class ConfigMismatchError(ValueError):
    """Raised when train_config feature settings disagree with data_config."""


def check_alignment(features: FeatureConfig, data: DataConfig) -> None:
    """Raise :class:`ConfigMismatchError` if feature settings disagree with data config."""
    problems: list[str] = []
    if features.image_size != data.image_size:
        problems.append(f"image_size {features.image_size} != data_config {data.image_size}")
    image = (data.extra or {}).get("image", {})
    for key, ours in (("mean", features.mean), ("std", features.std)):
        theirs = image.get(key)
        if theirs is not None and tuple(float(v) for v in theirs) != tuple(ours):
            problems.append(f"imagenet_{key} {list(ours)} != data_config {theirs}")
    if features.numerical_cols != data.numerical_cols:
        problems.append(f"numerical {features.numerical_cols} != {data.numerical_cols}")
    if features.categorical_cols != data.categorical_cols:
        problems.append(f"categorical {features.categorical_cols} != {data.categorical_cols}")
    if problems:
        raise ConfigMismatchError("train_config / data_config mismatch: " + "; ".join(problems))


def load_feature_config(
    path: str | Path = DEFAULT_TRAIN_CONFIG_PATH,
    data_config: DataConfig | str | Path | None = None,
) -> FeatureConfig:
    """Load the ``data``/``tabular``/``augmentation`` sections of ``train_config.yaml``.

    If ``data_config`` is given (or referenced via ``data.data_config`` in the YAML),
    alignment is verified with :func:`check_alignment`.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    data = raw.get("data", {}) or {}
    tab = raw.get("tabular", {}) or {}
    d = FeatureConfig()
    cfg = FeatureConfig(
        image_size=int(data.get("image_size", d.image_size)),
        mean=tuple(float(v) for v in data.get("imagenet_mean", d.mean)),
        std=tuple(float(v) for v in data.get("imagenet_std", d.std)),
        batch_size=int(data.get("batch_size", d.batch_size)),
        eval_batch_size=int(data.get("eval_batch_size", d.eval_batch_size)),
        num_workers=int(data.get("num_workers", d.num_workers)),
        pin_memory=bool(data.get("pin_memory", d.pin_memory)),
        numerical_cols=tuple(tab.get("numerical", d.numerical_cols)),
        categorical_cols=tuple(tab.get("categorical", d.categorical_cols)),
        add_missing_indicator=bool(tab.get("add_missing_indicator", d.add_missing_indicator)),
        unknown_token=str(tab.get("unknown_token", d.unknown_token)),
        preprocessor_filename=str(tab.get("preprocessor_filename", d.preprocessor_filename)),
        augmentation=AugmentationConfig.from_dict(raw.get("augmentation")),
    )

    if data_config is None and data.get("data_config"):
        candidate = Path(data["data_config"])
        if not candidate.is_absolute() and not candidate.exists():
            candidate = path.resolve().parent.parent / candidate  # relative to repo root
        data_config = candidate
    if data_config is not None:
        dc = data_config if isinstance(data_config, DataConfig) else load_data_config(data_config)
        check_alignment(cfg, dc)
    return cfg
