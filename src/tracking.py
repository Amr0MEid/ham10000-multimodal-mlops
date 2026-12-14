"""Experiment tracking with graceful fallback: MLflow (default) -> W&B -> no-op.

Tracking must never break training: any backend import/connection/logging error is
logged once as a warning and the tracker degrades to a no-op.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

BACKENDS = ("mlflow", "wandb", "none")
_MAX_PARAM_LEN = 500


def flatten_dict(d: Mapping[str, Any], prefix: str = "", sep: str = ".") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{sep}{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            out.update(flatten_dict(v, key, sep))
        else:
            out[key] = v
    return out


class Tracker:
    """Unified tracker. Use as a context manager::

        with Tracker.create("mlflow", cfg["tracking"], run_name="multimodal") as tr:
            tr.log_params(flat_cfg)
            tr.log_metrics({"val_macro_f1": 0.7}, step=1)
    """

    def __init__(self, backend: str = "none") -> None:
        self.backend = backend
        self._run: Any = None

    # ------------------------------------------------------------------ #
    @classmethod
    def create(
        cls,
        backend: str | None,
        tracking_cfg: Mapping[str, Any] | None = None,
        run_name: str | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> Tracker:
        cfg = dict(tracking_cfg or {})
        backend = (
            backend
            or cfg.get("backend")
            or ("wandb" if (cfg.get("wandb") or {}).get("enabled") else "mlflow")
        )
        backend = str(backend).lower()
        if backend not in BACKENDS:
            raise ValueError(f"tracking backend must be one of {BACKENDS}, got {backend!r}")
        tracker = cls(backend)
        if backend == "none":
            return tracker
        try:
            if backend == "mlflow":
                tracker._start_mlflow(cfg, run_name, tags)
            else:
                tracker._start_wandb(cfg, run_name, tags)
        except Exception as exc:  # never let tracking break training
            logger.warning("%s tracking unavailable (%s); continuing without tracking.",
                           backend, exc)
            tracker.backend = "none"
            tracker._run = None
        return tracker

    def _start_mlflow(self, cfg: dict, run_name: str | None, tags: Mapping | None) -> None:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow

        mlflow.set_tracking_uri(cfg.get("mlflow_tracking_uri", "sqlite:///mlflow.db"))
        mlflow.set_experiment(cfg.get("experiment_name", "ham10000-multimodal"))
        self._run = mlflow.start_run(run_name=run_name, tags=dict(tags or {}))
        logger.info("MLflow run %s (%s)", self._run.info.run_id, mlflow.get_tracking_uri())

    def _start_wandb(self, cfg: dict, run_name: str | None, tags: Mapping | None) -> None:
        import wandb  # optional dependency: pip install -e ".[tracking]"

        wcfg = dict(cfg.get("wandb", {}) or {})
        self._run = wandb.init(
            project=wcfg.get("project", "ham10000-multimodal-mlops"),
            name=run_name,
            tags=[f"{k}:{v}" for k, v in dict(tags or {}).items()],
            mode=os.environ.get("WANDB_MODE", wcfg.get("mode", "online")),
            reinit=True,
        )

    # ------------------------------------------------------------------ #
    @property
    def active(self) -> bool:
        return self.backend != "none" and self._run is not None

    def _safe(self, fn, *args, **kwargs) -> None:
        if not self.active:
            return
        try:
            fn(*args, **kwargs)
        except Exception as exc:
            logger.warning("%s logging failed (%s); disabling tracking.", self.backend, exc)
            self.backend = "none"

    def log_params(self, params: Mapping[str, Any]) -> None:
        flat = {k: str(v)[:_MAX_PARAM_LEN] for k, v in flatten_dict(params).items()}
        if self.backend == "mlflow":
            import mlflow

            self._safe(mlflow.log_params, flat)
        elif self.backend == "wandb":
            self._safe(self._run.config.update, flat, allow_val_change=True)

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        clean = {k: float(v) for k, v in metrics.items() if v is not None}
        if self.backend == "mlflow":
            import mlflow

            self._safe(mlflow.log_metrics, clean, step=step)
        elif self.backend == "wandb":
            self._safe(self._run.log, clean, step=step)

    def log_artifact(self, path: str | Path) -> None:
        path = Path(path)
        if not path.exists():
            return
        if self.backend == "mlflow":
            import mlflow

            self._safe(mlflow.log_artifact, str(path))
        elif self.backend == "wandb":
            self._safe(self._run.save, str(path), policy="now")

    def end(self, status: str = "FINISHED") -> None:
        if not self.active:
            return
        try:
            if self.backend == "mlflow":
                import mlflow

                mlflow.end_run(status=status)
            else:
                self._run.finish(exit_code=0 if status == "FINISHED" else 1)
        except Exception as exc:
            logger.warning("Failed to close %s run: %s", self.backend, exc)
        finally:
            self._run = None

    def __enter__(self) -> Tracker:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.end("FAILED" if exc_type else "FINISHED")
