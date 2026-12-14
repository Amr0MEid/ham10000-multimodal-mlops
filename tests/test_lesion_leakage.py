"""Offline tests for HAM10000 validation and leak-free lesion-grouped splitting.

All data is synthetic (tiny JPEGs written to ``tmp_path``); nothing under ``data/``
is read or written.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.config import DEFAULT_CLASSES, DataConfig, load_data_config
from src.data.split import (
    LeakageError,
    assert_no_lesion_overlap,
    make_label_map,
    split_ham10000,
)
from src.data.validate import (
    DX_TYPES,
    LOCALIZATIONS,
    REQUIRED_METADATA_COLUMNS,
    SEXES,
    DataValidationError,
    validate_images,
    validate_metadata,
)

CLASSES = DEFAULT_CLASSES
LESIONS_PER_CLASS = 10
PART_DIRS = ("HAM10000_images_part_1", "HAM10000_images_part_2")
SPLIT_PAIRS = [("train", "val"), ("train", "test"), ("val", "test")]


# --------------------------------------------------------------------------- #
# Synthetic dataset helpers
# --------------------------------------------------------------------------- #
def _write_jpg(path: Path, seed: int) -> None:
    color = (seed * 37 % 256, seed * 91 % 256, seed * 53 % 256)
    Image.new("RGB", (16, 16), color=color).save(path, format="JPEG", quality=90)


def _make_dataset(root: Path, seed: int = 0) -> tuple[DataConfig, pd.DataFrame]:
    """Create a HAM10000-like raw folder with multi-image lesions and NaN ages."""
    rng = np.random.default_rng(seed)
    raw = root / "raw"
    for d in PART_DIRS:
        (raw / d).mkdir(parents=True, exist_ok=True)

    rows, k = [], 0
    for ci, dx in enumerate(CLASSES):
        for li in range(LESIONS_PER_CLASS):
            lesion_id = f"HAM_{ci:02d}{li:05d}"
            # First lesion of each class always has 3 images -> guaranteed multi-image groups.
            n_images = 3 if li == 0 else int(rng.integers(1, 4))
            for _ in range(n_images):
                image_id = f"ISIC_{k:07d}"
                _write_jpg(raw / PART_DIRS[k % 2] / f"{image_id}.jpg", k)
                age = float(rng.integers(5, 90)) if rng.random() > 0.1 else np.nan
                rows.append(
                    {
                        "lesion_id": lesion_id,
                        "image_id": image_id,
                        "dx": dx,
                        "dx_type": str(rng.choice(DX_TYPES)),
                        "age": age,
                        "sex": str(rng.choice(SEXES)),
                        "localization": str(rng.choice(LOCALIZATIONS)),
                    }
                )
                k += 1

    df = pd.DataFrame(rows)
    df.loc[[0, 7], "age"] = np.nan  # realistic missing ages, guaranteed present
    df.to_csv(raw / "HAM10000_metadata.csv", index=False)
    cfg = DataConfig(raw_dir=raw, processed_dir=root / "processed")
    return cfg, df


@pytest.fixture
def synthetic_ham(tmp_path: Path) -> tuple[DataConfig, pd.DataFrame]:
    """Fresh, mutable synthetic dataset per test."""
    return _make_dataset(tmp_path)


@pytest.fixture(scope="module")
def split_bundle(tmp_path_factory: pytest.TempPathFactory):
    """Shared (read-only) synthetic dataset + saved splits for split-level tests."""
    cfg, df = _make_dataset(tmp_path_factory.mktemp("ham"))
    result = split_ham10000(cfg)  # reads metadata CSV from disk, saves CSVs
    return cfg, df, result


# --------------------------------------------------------------------------- #
# a) No lesion overlap across splits
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("a", "b"), SPLIT_PAIRS)
def test_no_lesion_overlap_between_splits(split_bundle, a: str, b: str) -> None:
    _, _, result = split_bundle
    splits = result.as_dict()
    overlap = set(splits[a]["lesion_id"]) & set(splits[b]["lesion_id"])
    assert overlap == set(), f"lesions leaked between {a} and {b}: {sorted(overlap)[:5]}"


@pytest.mark.parametrize(("a", "b"), SPLIT_PAIRS)
def test_saved_csvs_have_no_lesion_overlap(split_bundle, a: str, b: str) -> None:
    cfg, _, _ = split_bundle
    df_a = pd.read_csv(cfg.processed_dir / f"{a}.csv")
    df_b = pd.read_csv(cfg.processed_dir / f"{b}.csv")
    assert set(df_a["lesion_id"]).isdisjoint(df_b["lesion_id"])


def test_assert_no_lesion_overlap_detects_leak() -> None:
    train = pd.DataFrame({"lesion_id": ["L1", "L2"], "image_id": ["a", "b"]})
    test = pd.DataFrame({"lesion_id": ["L2", "L3"], "image_id": ["c", "d"]})
    with pytest.raises(LeakageError, match="L2"):
        assert_no_lesion_overlap({"train": train, "test": test})


# --------------------------------------------------------------------------- #
# b) All images of a lesion share one split
# --------------------------------------------------------------------------- #
def test_images_of_same_lesion_land_in_same_split(split_bundle) -> None:
    _, _, result = split_bundle
    combined = pd.concat(
        [part.assign(split=name) for name, part in result.as_dict().items()],
        ignore_index=True,
    )
    images_per_lesion = combined.groupby("lesion_id")["image_id"].nunique()
    multi = images_per_lesion[images_per_lesion > 1].index
    assert len(multi) >= len(CLASSES), "fixture must contain multi-image lesions"

    splits_per_lesion = combined.groupby("lesion_id")["split"].nunique()
    assert (splits_per_lesion == 1).all(), splits_per_lesion[splits_per_lesion > 1]


def test_splits_partition_every_image_exactly_once(split_bundle) -> None:
    _, df, result = split_bundle
    ids = pd.concat([p["image_id"] for p in result.as_dict().values()])
    assert ids.is_unique
    assert set(ids) == set(df["image_id"])
    assert all(len(p) > 0 for p in result.as_dict().values())
    assert set(result.train["dx"]) == set(CLASSES)


def test_split_is_deterministic_and_order_invariant(split_bundle) -> None:
    cfg, df, result = split_bundle
    shuffled = df.sample(frac=1.0, random_state=123).reset_index(drop=True)
    again = split_ham10000(cfg, metadata=shuffled, verify_images=False, save=False)
    for name in ("train", "val", "test"):
        assert set(again.as_dict()[name]["image_id"]) == set(result.as_dict()[name]["image_id"])


def test_labels_and_image_paths(split_bundle) -> None:
    cfg, _, result = split_bundle
    expected = {c: i for i, c in enumerate(CLASSES)}
    assert result.label_map == expected == make_label_map(CLASSES)
    saved_map = json.loads((cfg.processed_dir / "label_map.json").read_text(encoding="utf-8"))
    assert saved_map == expected

    for part in result.as_dict().values():
        assert (part["label"] == part["dx"].map(expected)).all()
        assert part["label"].between(0, len(CLASSES) - 1).all()
        assert all(Path(p).is_file() for p in part["image_path"])


@pytest.mark.parametrize(("val_fold", "test_fold"), [(0, 0), (0, 5), (-1, 1)])
def test_invalid_fold_settings_rejected(synthetic_ham, val_fold: int, test_fold: int) -> None:
    cfg, _ = synthetic_ham
    bad = DataConfig(
        raw_dir=cfg.raw_dir,
        processed_dir=cfg.processed_dir,
        val_fold=val_fold,
        test_fold=test_fold,
    )
    with pytest.raises(ValueError):
        split_ham10000(bad, save=False)


def test_repo_data_config_matches_split_settings() -> None:
    cfg = load_data_config(Path(__file__).resolve().parents[1] / "configs" / "data_config.yaml")
    assert cfg.classes == CLASSES
    assert (cfg.group_col, cfg.target_col) == ("lesion_id", "dx")
    assert (cfg.n_splits, cfg.val_fold, cfg.test_fold, cfg.random_state) == (5, 0, 1, 42)


# --------------------------------------------------------------------------- #
# c) Pandera metadata validation + image integrity
# --------------------------------------------------------------------------- #
def test_valid_metadata_passes_with_nan_age(synthetic_ham) -> None:
    cfg, _ = synthetic_ham
    df = pd.read_csv(cfg.metadata_path)
    assert df["age"].isna().sum() >= 2
    out = validate_metadata(df, CLASSES)
    assert len(out) == len(df)
    assert out["age"].dtype == np.float64
    assert out["age"].isna().sum() == df["age"].isna().sum()


def test_integer_age_column_is_coerced(synthetic_ham) -> None:
    _, df = synthetic_ham
    df = df.assign(age=df["age"].fillna(40).astype(int))
    assert validate_metadata(df, CLASSES)["age"].dtype == np.float64


@pytest.mark.parametrize("bad_dx", ["melanoma", "MEL", "", "unknown"])
def test_invalid_dx_fails(synthetic_ham, bad_dx: str) -> None:
    _, df = synthetic_ham
    df.loc[3, "dx"] = bad_dx
    with pytest.raises(DataValidationError, match="dx"):
        validate_metadata(df, CLASSES)


@pytest.mark.parametrize("column", REQUIRED_METADATA_COLUMNS)
def test_missing_required_column_fails(synthetic_ham, column: str) -> None:
    _, df = synthetic_ham
    with pytest.raises(DataValidationError, match=column):
        validate_metadata(df.drop(columns=[column]), CLASSES)


@pytest.mark.parametrize(
    ("column", "value"),
    [("age", -1.0), ("age", 500.0), ("sex", "M"), ("dx_type", "biopsy"), ("lesion_id", None)],
)
def test_invalid_field_values_fail(synthetic_ham, column: str, value) -> None:
    _, df = synthetic_ham
    df[column] = df[column].astype(object)
    df.loc[1, column] = value
    with pytest.raises(DataValidationError):
        validate_metadata(df, CLASSES)


def test_duplicate_image_id_fails(synthetic_ham) -> None:
    _, df = synthetic_ham
    df.loc[1, "image_id"] = df.loc[0, "image_id"]
    with pytest.raises(DataValidationError, match="image_id"):
        validate_metadata(df, CLASSES)


def test_validate_images_resolves_across_part_folders(synthetic_ham) -> None:
    cfg, df = synthetic_ham
    out = validate_images(df, cfg.image_dir_paths)
    parents = {Path(p).parent.name for p in out["image_path"]}
    assert parents == set(PART_DIRS)
    assert all(Path(p).is_file() for p in out["image_path"])


def _image_file(cfg: DataConfig, image_id: str) -> Path:
    return next(p for d in cfg.image_dir_paths if (p := d / f"{image_id}.jpg").exists())


def _delete(path: Path) -> None:
    path.unlink()


def _empty(path: Path) -> None:
    path.write_bytes(b"")


def _garbage(path: Path) -> None:
    path.write_bytes(b"this is definitely not a jpeg" * 10)


def _truncate(path: Path) -> None:
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [(_delete, "missing"), (_empty, "empty"), (_garbage, "corrupt"), (_truncate, "corrupt")],
    ids=["missing", "empty", "garbage", "truncated"],
)
def test_bad_image_files_fail(synthetic_ham, corrupt, message: str) -> None:
    cfg, df = synthetic_ham
    target_id = df.loc[5, "image_id"]
    corrupt(_image_file(cfg, target_id))
    with pytest.raises(DataValidationError, match=message) as exc_info:
        validate_images(df, cfg.image_dir_paths)
    assert target_id in str(exc_info.value)


def test_split_refuses_corrupted_dataset(synthetic_ham) -> None:
    cfg, df = synthetic_ham
    _garbage(_image_file(cfg, df.loc[0, "image_id"]))
    with pytest.raises(DataValidationError):
        split_ham10000(cfg, save=False)
    assert not cfg.processed_dir.exists()
