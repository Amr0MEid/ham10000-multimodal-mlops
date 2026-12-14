"""Classification losses for imbalanced HAM10000."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

LOSS_TYPES = ("focal", "weighted_ce")
_REDUCTIONS = ("mean", "sum", "none")


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al., 2017), computed in log-space for stability.

    ``FL(p_t) = -alpha_t * (1 - p_t)**gamma * log(p_t)``

    Args:
        gamma: focusing parameter (``0`` -> standard (weighted) cross-entropy).
        alpha: optional per-class weights, shape ``(C,)`` (e.g. ``compute_class_weights``).
        reduction: ``"mean"`` | ``"sum"`` | ``"none"``. ``"mean"`` is the plain mean over
            the batch (weights are not renormalised, so keep them ~mean 1).
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor | Sequence[float] | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if reduction not in _REDUCTIONS:
            raise ValueError(f"reduction must be one of {_REDUCTIONS}, got {reduction!r}")
        self.gamma = float(gamma)
        self.reduction = reduction
        if alpha is not None:
            alpha_t = torch.as_tensor(alpha, dtype=torch.float32).flatten()
            if not torch.isfinite(alpha_t).all() or (alpha_t < 0).any():
                raise ValueError("alpha must be finite and non-negative")
            self.register_buffer("alpha", alpha_t)
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 2:
            raise ValueError(f"logits must be (N, C), got {tuple(logits.shape)}")
        target = target.long().view(-1, 1)
        log_probs = F.log_softmax(logits.float(), dim=1)  # float32 even under AMP
        log_pt = log_probs.gather(1, target).squeeze(1)
        pt = log_pt.exp()
        focal = (1.0 - pt).clamp(min=0.0).pow(self.gamma) if self.gamma > 0 else 1.0
        loss = -focal * log_pt
        if self.alpha is not None:
            if self.alpha.numel() != logits.shape[1]:
                raise ValueError(
                    f"alpha has {self.alpha.numel()} entries but logits have "
                    f"{logits.shape[1]} classes"
                )
            loss = loss * self.alpha.to(loss.device)[target.squeeze(1)]

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

    def extra_repr(self) -> str:
        return f"gamma={self.gamma}, alpha={'yes' if self.alpha is not None else 'no'}, " \
            f"reduction={self.reduction!r}"


def build_loss(
    cfg: Mapping[str, Any] | None = None, class_weights: torch.Tensor | None = None
) -> nn.Module:
    """Build the training loss from the ``loss`` section of ``train_config.yaml``.

    Accepts either the ``loss`` section itself or the full config containing it.

    Keys: ``type`` (``focal`` | ``weighted_ce``), ``focal_gamma``, ``use_class_weights``,
    ``label_smoothing`` (weighted_ce only).

    Raises:
        ValueError: unknown type, or ``use_class_weights`` without ``class_weights``.
    """
    cfg = dict(cfg or {})
    if "loss" in cfg and isinstance(cfg["loss"], Mapping):
        cfg = dict(cfg["loss"])
    loss_type = str(cfg.get("type", "focal")).lower()
    if loss_type not in LOSS_TYPES:
        raise ValueError(f"loss type must be one of {LOSS_TYPES}, got {loss_type!r}")

    weights = None
    if cfg.get("use_class_weights", False):
        if class_weights is None:
            raise ValueError(
                "use_class_weights=true requires class_weights "
                "(see src.features.dataset.compute_class_weights)"
            )
        weights = torch.as_tensor(class_weights, dtype=torch.float32)

    if loss_type == "focal":
        return FocalLoss(gamma=float(cfg.get("focal_gamma", 2.0)), alpha=weights)
    return nn.CrossEntropyLoss(
        weight=weights, label_smoothing=float(cfg.get("label_smoothing", 0.0))
    )
