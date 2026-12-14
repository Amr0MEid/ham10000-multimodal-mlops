"""Probability calibration: Expected Calibration Error + temperature scaling.

Temperature scaling (Guo et al., 2017) learns a single scalar ``T > 0`` on held-out
validation logits; ``softmax(logits / T)`` keeps the argmax (accuracy unchanged) while
fixing over/under-confidence.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ArrayLike = np.ndarray | torch.Tensor
_MIN_T, _MAX_T = 1e-2, 100.0


def _to_numpy(x: ArrayLike) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def _to_tensor(x: ArrayLike, dtype: torch.dtype) -> torch.Tensor:
    return x.detach().to(dtype) if isinstance(x, torch.Tensor) else torch.as_tensor(x, dtype=dtype)


@dataclass(frozen=True)
class ECEResult:
    """ECE plus per-bin statistics for reliability diagrams.

    Empty bins have ``count == 0`` and confidence/accuracy ``0.0``.
    """

    ece: float
    mce: float
    bin_edges: np.ndarray       # (n_bins + 1,)
    bin_confidences: np.ndarray  # (n_bins,) mean max-probability per bin
    bin_accuracies: np.ndarray   # (n_bins,) accuracy per bin
    bin_counts: np.ndarray       # (n_bins,) samples per bin

    def __float__(self) -> float:
        return self.ece


def compute_ece(probs: ArrayLike, labels: ArrayLike, n_bins: int = 15) -> ECEResult:
    """Top-label Expected Calibration Error with equal-width confidence bins.

    ``ECE = sum_b (n_b / N) * |acc_b - conf_b|``; bins are ``(lo, hi]`` (first bin
    includes 0). Returns :class:`ECEResult` with ``ece`` in ``[0, 1]``.
    """
    p = _to_numpy(probs).astype(np.float64)
    y = _to_numpy(labels).astype(np.int64).ravel()
    if p.ndim != 2 or len(p) != len(y):
        raise ValueError(f"Expected probs (N, C) and labels (N,), got {p.shape} and {y.shape}")
    if len(y) == 0:
        raise ValueError("Cannot compute ECE on empty inputs")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.ceil(conf * n_bins).astype(np.int64) - 1, 0, n_bins - 1)

    counts = np.bincount(idx, minlength=n_bins).astype(np.int64)
    conf_sum = np.bincount(idx, weights=conf, minlength=n_bins)
    acc_sum = np.bincount(idx, weights=correct, minlength=n_bins)
    nonzero = counts > 0
    bin_conf = np.where(nonzero, conf_sum / np.maximum(counts, 1), 0.0)
    bin_acc = np.where(nonzero, acc_sum / np.maximum(counts, 1), 0.0)

    gaps = np.abs(bin_acc - bin_conf)
    ece = float(np.sum(gaps * counts) / len(y))
    mce = float(gaps[nonzero].max()) if nonzero.any() else 0.0
    return ECEResult(
        ece=min(max(ece, 0.0), 1.0),
        mce=mce,
        bin_edges=edges,
        bin_confidences=bin_conf,
        bin_accuracies=bin_acc,
        bin_counts=counts,
    )


def negative_log_likelihood(logits: ArrayLike, labels: ArrayLike) -> float:
    """Mean NLL (cross-entropy) of ``softmax(logits)``."""
    lg = _to_tensor(logits, torch.float64)
    y = _to_tensor(labels, torch.int64).view(-1)
    return float(F.cross_entropy(lg, y))


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling. ``T = exp(log_t)`` is always positive."""

    def __init__(self, temperature: float = 1.0) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.log_t = nn.Parameter(torch.tensor(math.log(temperature), dtype=torch.float64))
        self.nll_before_: float | None = None
        self.nll_after_: float | None = None

    @property
    def temperature(self) -> float:
        return float(self.log_t.detach().exp())

    def fit(
        self,
        val_logits: ArrayLike,
        val_labels: ArrayLike,
        max_iter: int = 100,
        lr: float = 0.01,
    ) -> TemperatureScaler:
        """Minimise validation NLL over ``T`` with L-BFGS (strong-Wolfe line search).

        Never worsens NLL: if optimisation fails to improve on ``T = 1``, ``T`` is reset.
        """
        logits = _to_tensor(val_logits, torch.float64).cpu()
        labels = _to_tensor(val_labels, torch.int64).cpu().view(-1)
        if logits.ndim != 2 or len(logits) != len(labels):
            raise ValueError(
                f"Expected logits (N, C) and labels (N,), got {tuple(logits.shape)} "
                f"and {tuple(labels.shape)}"
            )

        with torch.no_grad():
            self.log_t.zero_()
            self.nll_before_ = float(F.cross_entropy(logits, labels))

        optimizer = torch.optim.LBFGS(
            [self.log_t], lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe"
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = F.cross_entropy(logits / self.log_t.exp(), labels)
            loss.backward()
            return loss

        optimizer.step(closure)

        with torch.no_grad():
            self.log_t.clamp_(math.log(_MIN_T), math.log(_MAX_T))
            nll = float(F.cross_entropy(logits / self.log_t.exp(), labels))
            if not math.isfinite(nll) or nll > self.nll_before_:
                self.log_t.zero_()
                nll = self.nll_before_
            self.nll_after_ = nll
        return self

    def transform(self, logits: ArrayLike) -> ArrayLike:
        """Return ``logits / T`` (same type as input: tensor or ndarray)."""
        t = self.temperature
        if isinstance(logits, torch.Tensor):
            return logits / t
        return np.asarray(logits, dtype=np.float64) / t

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.log_t.exp().to(logits.dtype)

    def predict_proba(self, logits: ArrayLike) -> ArrayLike:
        scaled = self.transform(logits)
        if isinstance(scaled, torch.Tensor):
            return torch.softmax(scaled, dim=-1)
        scaled = scaled - scaled.max(axis=-1, keepdims=True)
        e = np.exp(scaled)
        return e / e.sum(axis=-1, keepdims=True)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "temperature": self.temperature,
            "nll_before": self.nll_before_,
            "nll_after": self.nll_after_,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> TemperatureScaler:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(float(payload["temperature"]))
        obj.nll_before_ = payload.get("nll_before")
        obj.nll_after_ = payload.get("nll_after")
        return obj

    def extra_repr(self) -> str:
        return f"temperature={self.temperature:.4f}"
