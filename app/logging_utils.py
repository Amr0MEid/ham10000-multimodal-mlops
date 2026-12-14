"""Prediction logging to a local Parquet file, optionally mirrored to a Hugging Face Dataset.

Local log (always): ``artifacts/multimodal/production_logs.parquet`` (``HAM_LOG_PATH``).
Remote mirror (optional): set ``HF_TOKEN`` **and** ``HF_DATASET_REPO`` (e.g.
``user/ham10000-production-logs``). Uploads run in a background thread every
``HF_UPLOAD_EVERY`` predictions (default 10) and never block or break inference.

Columns mirror ``reference_embeddings.parquet`` (``age``, ``sex``, ``localization``,
``pred_dx``, ``confidence``, ``prob_*``, ``emb_*``) so drift monitoring can compare them
directly.
"""

from __future__ import annotations

import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from app.inference import PredictionResult

logger = logging.getLogger(__name__)

DEFAULT_LOG_PATH = Path("artifacts/multimodal/production_logs.parquet")


class PredictionLogger:
    def __init__(
        self,
        path: str | Path = DEFAULT_LOG_PATH,
        hf_repo: str | None = None,
        hf_token: str | None = None,
        upload_every: int = 10,
        path_in_repo: str = "data/production_logs.parquet",
    ) -> None:
        self.path = Path(path)
        self.hf_repo = hf_repo or None
        self.hf_token = hf_token or None
        self.upload_every = max(1, int(upload_every))
        self.path_in_repo = path_in_repo
        self._lock = threading.Lock()
        self._since_upload = 0
        self._repo_ready = False
        self._threads: list[threading.Thread] = []

    @classmethod
    def from_env(cls, path: str | Path | None = None) -> PredictionLogger:
        return cls(
            path=path or os.environ.get("HAM_LOG_PATH", DEFAULT_LOG_PATH),
            hf_repo=os.environ.get("HF_DATASET_REPO"),
            hf_token=os.environ.get("HF_TOKEN"),
            upload_every=int(os.environ.get("HF_UPLOAD_EVERY", "10")),
        )

    @property
    def remote_enabled(self) -> bool:
        return bool(self.hf_repo and self.hf_token)

    # ------------------------------------------------------------------ #
    @staticmethod
    def build_row(
        result: PredictionResult,
        *,
        age: float | None,
        sex: str,
        localization: str,
        image: Image.Image | None = None,
        source: str = "upload",
        model_version: str = "",
    ) -> dict[str, Any]:
        age_missing = age is None or not np.isfinite(float(age))
        row: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "request_id": uuid.uuid4().hex,
            "model_version": model_version,
            "source": source,
            "age": np.nan if age_missing else float(age),
            "age_is_missing": bool(age_missing),
            "sex": sex,
            "localization": localization,
            "pred_label": result.pred_index,
            "pred_dx": result.pred_dx,
            "confidence": result.confidence,
            "temperature": float(result.temperature),
        }
        if image is not None:
            gray = np.asarray(image.convert("L"), dtype=np.float32)
            row.update(
                image_width=image.width,
                image_height=image.height,
                image_brightness=float(gray.mean()),
                image_contrast=float(gray.std()),
            )
        row.update({f"prob_{c}": float(p) for c, p in
                    zip(result.classes, result.probabilities, strict=True)})
        row.update({f"emb_{i:03d}": float(v) for i, v in enumerate(result.embedding)})
        return row

    def log(self, row: dict[str, Any]) -> dict[str, Any]:
        """Append one row (atomic rewrite under a lock) and schedule a remote upload."""
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            new = pd.DataFrame([row])
            if self.path.is_file():
                new = pd.concat([pd.read_parquet(self.path), new], ignore_index=True)
            tmp = self.path.with_suffix(".parquet.tmp")
            new.to_parquet(tmp, index=False)
            os.replace(tmp, self.path)
            self._since_upload += 1
            due = self.remote_enabled and self._since_upload >= self.upload_every
            if due:
                self._since_upload = 0
        if due:
            self.upload(blocking=False)
        return row

    # ------------------------------------------------------------------ #
    def upload(self, blocking: bool = True) -> bool:
        """Push the current log file to the HF Dataset repo. Returns False if skipped/failed."""
        if not self.remote_enabled:
            logger.debug("HF upload skipped (HF_TOKEN / HF_DATASET_REPO not set)")
            return False
        if not blocking:
            t = threading.Thread(target=self._upload, daemon=True, name="hf-log-upload")
            t.start()
            self._threads.append(t)
            return True
        return self._upload()

    def _upload(self) -> bool:
        try:
            from huggingface_hub import HfApi

            with self._lock:
                if not self.path.is_file():
                    return False
                payload = self.path.read_bytes()
            api = HfApi(token=self.hf_token)
            if not self._repo_ready:
                api.create_repo(self.hf_repo, repo_type="dataset", private=True, exist_ok=True)
                self._repo_ready = True
            api.upload_file(
                path_or_fileobj=payload,
                path_in_repo=self.path_in_repo,
                repo_id=self.hf_repo,
                repo_type="dataset",
                commit_message="Update production logs "
                f"({datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)",
            )
            logger.info("Uploaded prediction logs to hf.co/datasets/%s", self.hf_repo)
            return True
        except Exception as exc:  # remote logging must never break serving
            logger.warning("HF dataset upload failed: %s", exc)
            return False

    def flush(self, timeout: float = 30.0) -> None:
        """Wait for pending background uploads (used at shutdown and in tests)."""
        for t in self._threads:
            t.join(timeout)
        self._threads = [t for t in self._threads if t.is_alive()]
