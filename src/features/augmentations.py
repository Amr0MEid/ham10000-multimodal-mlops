"""Albumentations image transforms for dermoscopy images.

* train: Resize -> flips / 90-degree rotations -> mild affine -> mild brightness/contrast
         -> ImageNet Normalize -> ToTensorV2
* eval (val/test/inference): deterministic Resize -> Normalize -> ToTensorV2

Output: ``torch.float32`` tensor of shape ``(3, image_size, image_size)``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

# Albumentations checks PyPI for updates on import; keep tests/CI fully offline.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A  # noqa: E402
import cv2  # noqa: E402
from albumentations.pytorch import ToTensorV2  # noqa: E402

from src.features.config import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    AugmentationConfig,
    FeatureConfig,
)


def build_transforms(
    image_size: int = 224,
    is_train: bool = False,
    *,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    aug: AugmentationConfig | None = None,
    seed: int | None = None,
) -> A.Compose:
    """Build the train or eval transform pipeline.

    Args:
        image_size: output height == width.
        is_train: enable stochastic augmentations.
        mean, std: per-channel normalisation (ImageNet by default, for pretrained ConvNeXt).
        aug: augmentation parameters (defaults mirror ``train_config.yaml``).
        seed: optional Albumentations seed for reproducible augmentation streams.
    """
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}")
    aug = aug or AugmentationConfig()

    ops: list[A.BasicTransform] = [
        A.Resize(height=image_size, width=image_size, interpolation=cv2.INTER_AREA)
    ]
    if is_train:
        ops += [
            A.HorizontalFlip(p=aug.horizontal_flip_p),
            A.VerticalFlip(p=aug.vertical_flip_p),
            A.RandomRotate90(p=aug.random_rotate90_p),
            A.Affine(
                rotate=(-aug.rotate_limit, aug.rotate_limit),
                scale=tuple(aug.scale),
                translate_percent=(-aug.translate_percent, aug.translate_percent),
                border_mode=cv2.BORDER_REFLECT_101,  # lesions have no natural border
                p=aug.affine_p,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=aug.brightness_limit,
                contrast_limit=aug.contrast_limit,
                p=aug.brightness_contrast_p,
            ),
        ]
    ops += [
        A.Normalize(mean=tuple(mean), std=tuple(std), max_pixel_value=255.0),
        ToTensorV2(),
    ]
    return A.Compose(ops, seed=seed)


def build_transforms_from_config(
    cfg: FeatureConfig, is_train: bool, seed: int | None = None
) -> A.Compose:
    return build_transforms(
        cfg.image_size,
        is_train,
        mean=cfg.mean,
        std=cfg.std,
        aug=cfg.augmentation,
        seed=seed,
    )
