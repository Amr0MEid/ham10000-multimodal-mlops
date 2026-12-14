"""Single-modality baselines for benchmarking against the multimodal fusion model.

* ``TabularLightGBMBaseline`` -- clinical metadata only (``TabularPreprocessor`` output).
* ``ImageOnlyConvNeXt``       -- same timm backbone, no tabular input.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import torch
from torch import nn

from src.models.multimodal import (
    DEFAULT_BACKBONE,
    build_param_groups,
    create_backbone,
)

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "class_weight": "balanced",
    "n_jobs": -1,
}
_FORMAT_VERSION = 1
_SUPPORTS_EVAL_XY = "eval_X" in inspect.signature(lgb.LGBMClassifier.fit).parameters


# --------------------------------------------------------------------------- #
# Tabular-only
# --------------------------------------------------------------------------- #
class TabularLightGBMBaseline:
    """LightGBM multiclass classifier on preprocessed tabular features.

    ``predict_proba`` always returns ``(N, num_classes)`` columns ordered by label id,
    even if some classes were absent from the training labels (their column is 0).
    """

    def __init__(
        self,
        num_classes: int = 7,
        params: Mapping[str, Any] | None = None,
        early_stopping_rounds: int | None = 50,
        random_state: int = 42,
    ) -> None:
        self.num_classes = num_classes
        self.params = {**DEFAULT_LGBM_PARAMS, **dict(params or {})}
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        self.model_: lgb.LGBMClassifier | None = None

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], num_classes: int = 7) -> TabularLightGBMBaseline:
        """Build from ``train_config`` (full config, ``baseline`` or ``tabular_lightgbm``)."""
        c = dict(cfg)
        c = dict(c.get("baseline", c))
        c = dict(c.get("tabular_lightgbm", c))
        return cls(
            num_classes=num_classes,
            params=c.get("params"),
            early_stopping_rounds=c.get("early_stopping_rounds", 50),
            random_state=int(dict(cfg).get("seed", 42)),
        )

    @property
    def is_fitted(self) -> bool:
        return self.model_ is not None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> TabularLightGBMBaseline:
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError(f"Expected X (N, D) and y (N,), got {X.shape} and {y.shape}")
        if y.min() < 0 or y.max() >= self.num_classes:
            raise ValueError(f"labels must be in [0, {self.num_classes})")

        self.model_ = lgb.LGBMClassifier(
            objective="multiclass",
            random_state=self.random_state,
            verbosity=-1,
            **self.params,
        )
        fit_kwargs: dict[str, Any] = {}
        if X_val is not None and y_val is not None:
            X_val = np.asarray(X_val, dtype=np.float32)
            y_val = np.asarray(y_val, dtype=np.int64)
            if _SUPPORTS_EVAL_XY:  # LightGBM >= 4.7: eval_set is deprecated
                fit_kwargs.update(eval_X=(X_val,), eval_y=(y_val,))
            else:  # pragma: no cover - older LightGBM
                fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["eval_metric"] = "multi_logloss"
            if self.early_stopping_rounds:
                fit_kwargs["callbacks"] = [
                    lgb.early_stopping(self.early_stopping_rounds, verbose=False)
                ]
        self.model_.fit(X, y, **fit_kwargs)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("TabularLightGBMBaseline is not fitted; call fit() first.")
        raw = self.model_.predict_proba(np.asarray(X, dtype=np.float32))
        proba = np.zeros((raw.shape[0], self.num_classes), dtype=np.float64)
        proba[:, np.asarray(self.model_.classes_, dtype=np.int64)] = raw
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def save(self, path: str | Path) -> Path:
        if self.model_ is None:
            raise RuntimeError("Cannot save an unfitted baseline.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"format_version": _FORMAT_VERSION, "baseline": self}, path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> TabularLightGBMBaseline:
        payload = joblib.load(Path(path))
        obj = payload.get("baseline") if isinstance(payload, dict) else payload
        if not isinstance(obj, cls):
            raise TypeError(f"{path} does not contain a {cls.__name__}")
        return obj


# --------------------------------------------------------------------------- #
# Image-only
# --------------------------------------------------------------------------- #
class ImageOnlyConvNeXt(nn.Module):
    """ConvNeXt classifier on images only (same backbone/pooling as the multimodal net).

    ``forward(image, tabular=None)`` ignores ``tabular`` so the same training loop can
    drive both models.
    """

    def __init__(
        self,
        num_classes: int = 7,
        backbone: str = DEFAULT_BACKBONE,
        pretrained: bool = False,
        dropout: float = 0.3,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.backbone = create_backbone(backbone, pretrained, drop_path_rate)
        self.img_dim = int(self.backbone.num_features)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.img_dim, num_classes))

    @classmethod
    def from_config(
        cls, cfg: Mapping[str, Any], pretrained: bool | None = None, num_classes: int = 7
    ) -> ImageOnlyConvNeXt:
        c = dict(cfg)
        c = dict(c.get("baseline", c))
        c = dict(c.get("image_only", c))
        return cls(
            num_classes=num_classes,
            backbone=str(c.get("backbone", DEFAULT_BACKBONE)),
            pretrained=bool(c.get("pretrained", False)) if pretrained is None else pretrained,
            dropout=float(c.get("dropout", 0.3)),
            drop_path_rate=float(c.get("drop_path_rate", 0.0)),
        )

    def forward_with_aux(
        self, image: torch.Tensor, tabular: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(logits, image_embedding (B,768), cam_feature_maps (B,768,H',W'))``."""
        fmap = self.backbone.forward_features(image)
        emb = self.backbone.forward_head(fmap, pre_logits=True)
        return self.head(emb), emb, fmap

    def forward(self, image: torch.Tensor, tabular: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_with_aux(image)[0]

    def get_param_groups(
        self, backbone_lr: float, head_lr: float, weight_decay: float = 0.05
    ) -> list[dict[str, Any]]:
        return build_param_groups(self.backbone, [self.head], backbone_lr, head_lr, weight_decay)

    def freeze_backbone(self, freeze: bool = True) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = not freeze
