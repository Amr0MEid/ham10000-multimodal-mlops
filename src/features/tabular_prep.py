"""Tabular preprocessing for HAM10000 clinical metadata (``age``, ``sex``, ``localization``).

Fit **only on the training split**; apply the fitted transform to val/test/inference.

Output feature layout ``(N, D_tab)`` float32::

    [ <numerical, standardized> ..., <numerical>_is_missing ..., <one-hot categoricals> ... ]
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import OneHotEncoder

_MISSING_STRINGS = frozenset({"", "nan", "none", "null", "na", "n/a", "?"})
_FORMAT_VERSION = 1


class NotFittedError(RuntimeError):
    """Raised when transform/output_dim is used before :meth:`TabularPreprocessor.fit`."""


def normalize_categorical(values: pd.Series, unknown_token: str = "unknown") -> pd.Series:
    """Lower-case + strip strings; map NaN / empty / null-like strings to ``unknown_token``."""

    def _norm(v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
            return unknown_token
        s = str(v).strip().lower()
        return unknown_token if s in _MISSING_STRINGS else s

    return values.map(_norm).astype(object)


class TabularPreprocessor:
    """Train-only fitted preprocessor for clinical tabular features.

    * numerical: optional ``<col>_is_missing`` indicator (computed **before** imputation),
      median imputation, standardisation (train mean/std of the imputed values).
    * categorical: string normalisation + ``OneHotEncoder(handle_unknown="ignore")``;
      unseen categories at inference encode as an all-zero block.
    """

    def __init__(
        self,
        numerical_cols: Sequence[str] = ("age",),
        categorical_cols: Sequence[str] = ("sex", "localization"),
        add_missing_indicator: bool = True,
        unknown_token: str = "unknown",
    ) -> None:
        self.numerical_cols = tuple(numerical_cols)
        self.categorical_cols = tuple(categorical_cols)
        self.add_missing_indicator = add_missing_indicator
        self.unknown_token = unknown_token

        self.medians_: dict[str, float] = {}
        self.means_: dict[str, float] = {}
        self.stds_: dict[str, float] = {}
        self.encoder_: OneHotEncoder | None = None
        self.feature_names_: list[str] = []
        self.n_fit_samples_: int = 0
        self.sklearn_version_: str = sklearn.__version__
        self._fitted = False

    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(cls, cfg: Any) -> TabularPreprocessor:
        """Build from a :class:`src.features.config.FeatureConfig`."""
        return cls(
            numerical_cols=cfg.numerical_cols,
            categorical_cols=cfg.categorical_cols,
            add_missing_indicator=cfg.add_missing_indicator,
            unknown_token=cfg.unknown_token,
        )

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def feature_names(self) -> list[str]:
        self._check_fitted()
        return list(self.feature_names_)

    @property
    def output_dim(self) -> int:
        self._check_fitted()
        return len(self.feature_names_)

    @property
    def required_columns(self) -> tuple[str, ...]:
        return self.numerical_cols + self.categorical_cols

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise NotFittedError("TabularPreprocessor is not fitted; call fit(train_df) first.")

    def _check_columns(self, df: pd.DataFrame) -> None:
        missing = [c for c in self.required_columns if c not in df.columns]
        if missing:
            raise KeyError(f"Missing tabular column(s): {missing}")

    def _numeric(self, df: pd.DataFrame, col: str) -> pd.Series:
        s = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
        return s.replace([np.inf, -np.inf], np.nan)

    def _categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {c: normalize_categorical(df[c], self.unknown_token) for c in self.categorical_cols},
            index=df.index,
        )

    # ------------------------------------------------------------------ #
    def fit(self, train_df: pd.DataFrame) -> TabularPreprocessor:
        """Learn imputation/scaling statistics and categories from the TRAIN split only."""
        self._check_columns(train_df)
        if len(train_df) == 0:
            raise ValueError("Cannot fit TabularPreprocessor on an empty DataFrame.")

        self.medians_, self.means_, self.stds_ = {}, {}, {}
        for col in self.numerical_cols:
            s = self._numeric(train_df, col)
            median = float(s.median()) if s.notna().any() else 0.0
            imputed = s.fillna(median)
            std = float(imputed.std(ddof=0))
            self.medians_[col] = median
            self.means_[col] = float(imputed.mean())
            self.stds_[col] = std if np.isfinite(std) and std > 1e-12 else 1.0

        names = list(self.numerical_cols)
        if self.add_missing_indicator:
            names += [f"{c}_is_missing" for c in self.numerical_cols]

        if self.categorical_cols:
            self.encoder_ = OneHotEncoder(
                handle_unknown="ignore", sparse_output=False, dtype=np.float32
            )
            self.encoder_.fit(self._categoricals(train_df))
            names += list(self.encoder_.get_feature_names_out(list(self.categorical_cols)))
        else:
            self.encoder_ = None

        self.feature_names_ = names
        self.n_fit_samples_ = len(train_df)
        self.sklearn_version_ = sklearn.__version__
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Return a finite, C-contiguous ``float32`` array of shape ``(len(df), output_dim)``."""
        self._check_fitted()
        self._check_columns(df)

        blocks: list[np.ndarray] = []
        nums, flags = [], []
        for col in self.numerical_cols:
            s = self._numeric(df, col)
            flags.append(s.isna().to_numpy(dtype=np.float32))
            z = (s.fillna(self.medians_[col]) - self.means_[col]) / self.stds_[col]
            nums.append(z.to_numpy(dtype=np.float32))
        if nums:
            blocks.append(np.stack(nums, axis=1))
        if self.add_missing_indicator and flags:
            blocks.append(np.stack(flags, axis=1))
        if self.encoder_ is not None:
            blocks.append(self.encoder_.transform(self._categoricals(df)).astype(np.float32))

        out = (
            np.concatenate(blocks, axis=1)
            if blocks
            else np.zeros((len(df), 0), dtype=np.float32)
        )
        out = np.ascontiguousarray(out, dtype=np.float32)
        if not np.isfinite(out).all():  # pragma: no cover - guarded by imputation above
            raise ValueError("TabularPreprocessor produced non-finite values.")
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        return self.fit(train_df).transform(train_df)

    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> Path:
        """Persist with joblib (fitted state only)."""
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"format_version": _FORMAT_VERSION, "preprocessor": self}, path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> TabularPreprocessor:
        payload = joblib.load(Path(path))
        obj = payload.get("preprocessor") if isinstance(payload, dict) else payload
        if not isinstance(obj, cls):
            raise TypeError(f"{path} does not contain a {cls.__name__}")
        if not obj.is_fitted:
            raise NotFittedError(f"{path} contains an unfitted {cls.__name__}")
        return obj

    def __repr__(self) -> str:
        state = f"output_dim={len(self.feature_names_)}" if self._fitted else "unfitted"
        return (
            f"{type(self).__name__}(numerical={list(self.numerical_cols)}, "
            f"categorical={list(self.categorical_cols)}, {state})"
        )
