"""Leak-free Train / Val / Test splits for HAM10000 via ``StratifiedGroupKFold``.

All images of a lesion (``lesion_id``) land in exactly one split, while the class
distribution (``dx``) is approximately preserved across splits.

CLI:
    python -m src.data.split [--config configs/data_config.yaml] [--no-verify-images]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.config import DEFAULT_DATA_CONFIG_PATH, DataConfig, load_data_config
from src.data.validate import (
    DataValidationError,
    build_image_index,
    load_metadata,
    validate_images,
    validate_metadata,
)

logger = logging.getLogger(__name__)

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
LABEL_COL = "label"
FOLD_COL = "fold"
SPLIT_COL = "split"
IMAGE_PATH_COL = "image_path"


class LeakageError(AssertionError):
    """Raised when the same group (lesion) appears in more than one split."""


@dataclass
class SplitResult:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    label_map: dict[str, int]
    output_paths: dict[str, Path] = field(default_factory=dict)

    def as_dict(self) -> dict[str, pd.DataFrame]:
        return {"train": self.train, "val": self.val, "test": self.test}


def make_label_map(classes: Sequence[str]) -> dict[str, int]:
    """Deterministic ``dx -> label`` mapping following the configured class order."""
    if len(set(classes)) != len(classes):
        raise ValueError(f"Duplicate classes in config: {list(classes)}")
    return {c: i for i, c in enumerate(classes)}


def assign_folds(
    df: pd.DataFrame,
    *,
    group_col: str = "lesion_id",
    target_col: str = "dx",
    n_splits: int = 5,
    random_state: int = 42,
    shuffle: bool = True,
) -> np.ndarray:
    """Return the ``StratifiedGroupKFold`` test-fold index (0..n_splits-1) of every row."""
    if n_splits < 3:
        raise ValueError(f"n_splits must be >= 3 to carve train/val/test, got {n_splits}")
    n_groups = df[group_col].nunique()
    if n_groups < n_splits:
        raise ValueError(f"Need at least n_splits={n_splits} groups, found {n_groups}")

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state if shuffle else None,
    )
    folds = np.full(len(df), -1, dtype=int)
    for fold, (_, test_idx) in enumerate(
        sgkf.split(np.zeros(len(df)), df[target_col].to_numpy(), df[group_col].to_numpy())
    ):
        folds[test_idx] = fold
    assert (folds >= 0).all(), "every row must be assigned to a fold"
    return folds


def assert_no_lesion_overlap(
    splits: Mapping[str, pd.DataFrame], group_col: str = "lesion_id"
) -> None:
    """Assert no ``group_col`` value is shared by any pair of splits."""
    for (name_a, a), (name_b, b) in combinations(splits.items(), 2):
        overlap = set(a[group_col]) & set(b[group_col])
        if overlap:
            preview = sorted(overlap)[:5]
            raise LeakageError(
                f"{len(overlap)} {group_col}(s) shared between {name_a!r} and {name_b!r}, "
                f"e.g. {preview}"
            )


def _order_columns(df: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    first = [
        config.image_id_col,
        config.group_col,
        config.target_col,
        LABEL_COL,
        "dx_type",
        *config.tabular_cols,
        IMAGE_PATH_COL,
        FOLD_COL,
    ]
    first = [c for c in dict.fromkeys(first) if c in df.columns]
    rest = [c for c in df.columns if c not in first and c != SPLIT_COL]
    return df[first + rest]


def split_ham10000(
    config: DataConfig | str | Path = DEFAULT_DATA_CONFIG_PATH,
    *,
    metadata: pd.DataFrame | None = None,
    verify_images: bool = True,
    full_decode: bool = True,
    save: bool = True,
) -> SplitResult:
    """Validate HAM10000 and create leak-free train/val/test splits.

    Steps: Pandera-validate metadata -> resolve (and verify) image files ->
    ``StratifiedGroupKFold`` by ``group_col`` stratified on ``target_col`` ->
    fold ``val_fold`` = val, fold ``test_fold`` = test, the rest = train ->
    map ``dx`` to integer ``label`` -> assert zero lesion overlap -> save CSVs.

    Args:
        config: a :class:`DataConfig` or a path to ``data_config.yaml``.
        metadata: optional pre-loaded metadata (defaults to ``config.metadata_path``).
        verify_images: open/verify every image with PIL (missing files always fail).
        full_decode: also decode pixel data when verifying (catches truncated JPEGs).
        save: write ``train.csv``, ``val.csv``, ``test.csv``, ``label_map.json``
            to ``config.processed_dir``.
    """
    cfg = config if isinstance(config, DataConfig) else load_data_config(config)
    if cfg.val_fold == cfg.test_fold:
        raise ValueError(f"val_fold and test_fold must differ (both {cfg.val_fold})")
    for name, fold in (("val_fold", cfg.val_fold), ("test_fold", cfg.test_fold)):
        if not 0 <= fold < cfg.n_splits:
            raise ValueError(f"{name}={fold} out of range for n_splits={cfg.n_splits}")

    df = metadata.copy() if metadata is not None else load_metadata(cfg.metadata_path)
    df = validate_metadata(df, cfg.classes)
    if verify_images:
        df = validate_images(
            df,
            cfg.image_dir_paths,
            image_id_col=cfg.image_id_col,
            ext=cfg.image_ext,
            full_decode=full_decode,
            path_col=IMAGE_PATH_COL,
        )
    else:
        df = _attach_paths_only(df, cfg)

    label_map = make_label_map(cfg.classes)
    df[LABEL_COL] = df[cfg.target_col].map(label_map).astype(int)

    # Sort for determinism independent of input row order.
    df = df.sort_values([cfg.group_col, cfg.image_id_col], kind="mergesort").reset_index(
        drop=True
    )
    df[FOLD_COL] = assign_folds(
        df,
        group_col=cfg.group_col,
        target_col=cfg.target_col,
        n_splits=cfg.n_splits,
        random_state=cfg.random_state,
        shuffle=cfg.shuffle,
    )
    df[SPLIT_COL] = np.select(
        [df[FOLD_COL] == cfg.val_fold, df[FOLD_COL] == cfg.test_fold],
        ["val", "test"],
        default="train",
    )

    splits = {
        name: _order_columns(df[df[SPLIT_COL] == name], cfg).reset_index(drop=True)
        for name in SPLIT_NAMES
    }
    assert_no_lesion_overlap(splits, cfg.group_col)
    if sum(len(s) for s in splits.values()) != len(df):
        raise AssertionError("splits do not partition the dataset")

    result = SplitResult(**splits, label_map=label_map)
    _log_summary(result, cfg)

    if save:
        cfg.processed_dir.mkdir(parents=True, exist_ok=True)
        for name, part in splits.items():
            path = cfg.processed_dir / f"{name}.csv"
            part.to_csv(path, index=False)
            result.output_paths[name] = path
        label_path = cfg.processed_dir / "label_map.json"
        label_path.write_text(json.dumps(label_map, indent=2), encoding="utf-8")
        result.output_paths["label_map"] = label_path
        logger.info("Saved splits to %s", cfg.processed_dir)
    return result


def _attach_paths_only(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Resolve paths without PIL decoding; still fails on missing/empty files."""
    index = build_image_index(cfg.image_dir_paths, ext=cfg.image_ext)
    paths = df[cfg.image_id_col].astype(str).map(index)
    bad = paths.isna() | paths.map(lambda p: p is not None and p.stat().st_size == 0)
    if bad.any():
        missing = df.loc[bad, cfg.image_id_col].head(5).tolist()
        raise DataValidationError(f"{int(bad.sum())} image(s) missing or empty, e.g. {missing}")
    out = df.copy()
    out[IMAGE_PATH_COL] = paths.map(lambda p: p.as_posix())
    return out


def _log_summary(result: SplitResult, cfg: DataConfig) -> None:
    for name, part in result.as_dict().items():
        dist = part[cfg.target_col].value_counts(normalize=True).reindex(cfg.classes, fill_value=0)
        logger.info(
            "%-5s: %5d images, %5d lesions | %s",
            name,
            len(part),
            part[cfg.group_col].nunique(),
            " ".join(f"{c}={v:.3f}" for c, v in dist.items()),
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create leak-free HAM10000 splits.")
    parser.add_argument("--config", default=str(DEFAULT_DATA_CONFIG_PATH))
    parser.add_argument(
        "--no-verify-images",
        action="store_true",
        help="Only check image files exist (skip PIL open/verify).",
    )
    parser.add_argument("--no-decode", action="store_true", help="Skip full pixel decoding.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    try:
        split_ham10000(
            args.config,
            verify_images=not args.no_verify_images,
            full_decode=not args.no_decode,
        )
    except (DataValidationError, FileNotFoundError, LeakageError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
