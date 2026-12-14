"""Offline shape / dtype / alignment tests for the multimodal feature pipeline.

Synthetic DataFrames + tiny JPEGs in ``tmp_path`` only; nothing under ``data/`` is used.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.features.augmentations import build_transforms, build_transforms_from_config
from src.features.config import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ConfigMismatchError,
    FeatureConfig,
    check_alignment,
    load_feature_config,
)
from src.features.dataset import NO_LABEL, MultimodalDataset, compute_class_weights
from src.features.tabular_prep import NotFittedError, TabularPreprocessor

REPO_ROOT = Path(__file__).resolve().parents[1]
NUM_CLASSES = 7
IMAGE_SIZE = 64  # small for speed; 224 covered separately
COLOR_STEP = 20  # red-channel step between synthetic images (for alignment checks)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def train_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": [f"ISIC_{i:07d}" for i in range(8)],
            "age": [30.0, 40.0, np.nan, 50.0, 60.0, np.nan, 70.0, 45.0],
            "sex": ["male", "female", "male", "unknown", "female", "male", "female", "male"],
            "localization": ["back", "face", "back", "trunk", "face", "back", "trunk", "face"],
            "label": [0, 1, 2, 3, 4, 5, 6, 5],
        }
    )


@pytest.fixture
def val_df() -> pd.DataFrame:
    # Very different ages + unseen / messy categories to expose any leakage.
    return pd.DataFrame(
        {
            "image_id": ["ISIC_9000001", "ISIC_9000002", "ISIC_9000003", "ISIC_9000004"],
            "age": [85.0, np.nan, np.inf, 5.0],
            "sex": [" Male ", None, "", "other"],
            "localization": ["acral", "BACK", "nan", "ear"],
            "label": [4, 5, 5, 1],
        }
    )


@pytest.fixture
def fitted(train_df: pd.DataFrame) -> TabularPreprocessor:
    return TabularPreprocessor().fit(train_df)


def _write_rgb_jpg(path: Path, red: int, size: tuple[int, int] = (60, 45)) -> None:
    Image.new("RGB", size, color=(red, 128, 64)).save(path, format="JPEG", quality=95)


@pytest.fixture
def image_split(tmp_path: Path) -> pd.DataFrame:
    """10 solid-colour JPEGs (non-square, like HAM10000's 600x450) with known labels."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    rows = []
    for i in range(10):
        path = img_dir / f"ISIC_{i:07d}.jpg"
        _write_rgb_jpg(path, red=i * COLOR_STEP)
        rows.append(
            {
                "image_id": path.stem,
                "image_path": path.as_posix(),
                "age": 20.0 + 5 * i if i % 4 else np.nan,
                "sex": ("male", "female", "unknown")[i % 3],
                "localization": ("back", "face", "trunk", "lower extremity")[i % 4],
                "label": i % NUM_CLASSES,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# a) TabularPreprocessor
# --------------------------------------------------------------------------- #
def test_fit_statistics_come_from_train_only(train_df, val_df, fitted) -> None:
    train_age = train_df["age"]
    median = train_age.median()
    imputed = train_age.fillna(median)
    assert fitted.medians_["age"] == pytest.approx(median)
    assert fitted.means_["age"] == pytest.approx(imputed.mean())
    assert fitted.stds_["age"] == pytest.approx(imputed.std(ddof=0))
    assert fitted.n_fit_samples_ == len(train_df)

    before = (dict(fitted.medians_), dict(fitted.means_), list(fitted.feature_names))
    fitted.transform(val_df)  # transforming val must not mutate fitted state
    assert (dict(fitted.medians_), dict(fitted.means_), list(fitted.feature_names)) == before

    # Val NaN age is imputed with the TRAIN median, not the val median.
    out = fitted.transform(val_df)
    age_idx = fitted.feature_names.index("age")
    expected = (median - fitted.means_["age"]) / fitted.stds_["age"]
    assert out[1, age_idx] == pytest.approx(expected, abs=1e-6)


def test_val_only_categories_are_not_learned(fitted) -> None:
    names = fitted.feature_names
    assert not any("acral" in n or "ear" in n or "other" in n for n in names)
    assert set(names) >= {"localization_back", "localization_face", "localization_trunk"}


def test_age_is_missing_indicator(train_df, val_df, fitted) -> None:
    flag = fitted.feature_names.index("age_is_missing")
    assert fitted.feature_names.index("age") < flag  # indicator added alongside age
    np.testing.assert_array_equal(
        fitted.transform(train_df)[:, flag], train_df["age"].isna().to_numpy(np.float32)
    )
    # NaN and +inf both count as missing; real ages do not.
    np.testing.assert_array_equal(fitted.transform(val_df)[:, flag], [0.0, 1.0, 1.0, 0.0])


def test_unseen_and_messy_categories_handled(val_df, fitted) -> None:
    out = fitted.transform(val_df)
    names = fitted.feature_names
    loc = [i for i, n in enumerate(names) if n.startswith("localization_")]
    sex = {n: i for i, n in enumerate(names) if n.startswith("sex_")}

    assert out[0, loc].sum() == 0.0  # unseen "acral" -> all-zero block, no error
    assert out[3, loc].sum() == 0.0  # unseen "ear"
    assert out[1, names.index("localization_back")] == 1.0  # "BACK" normalised
    assert out[0, sex["sex_male"]] == 1.0  # " Male " normalised
    assert out[1, sex["sex_unknown"]] == 1.0  # None -> unknown
    assert out[2, sex["sex_unknown"]] == 1.0  # "" -> unknown
    assert out[3, list(sex.values())].sum() == 0.0  # unseen "other"


def test_output_is_finite_float32_with_consistent_dims(train_df, val_df, fitted) -> None:
    for df in (train_df, val_df):
        out = fitted.transform(df)
        assert out.dtype == np.float32
        assert out.shape == (len(df), fitted.output_dim)
        assert out.flags["C_CONTIGUOUS"]
        assert np.isfinite(out).all()
    assert len(fitted.feature_names) == fitted.output_dim
    # age, age_is_missing, sex x3 (female/male/unknown), localization x3 (back/face/trunk)
    assert fitted.output_dim == 1 + 1 + 3 + 3


def test_save_load_round_trip(tmp_path, val_df, fitted) -> None:
    path = fitted.save(tmp_path / "artifacts" / "tabular_preprocessor.joblib")
    assert path.is_file()
    loaded = TabularPreprocessor.load(path)
    assert loaded.feature_names == fitted.feature_names
    assert loaded.output_dim == fitted.output_dim
    np.testing.assert_array_equal(loaded.transform(val_df), fitted.transform(val_df))


def test_unfitted_and_missing_columns_raise(train_df, fitted) -> None:
    with pytest.raises(NotFittedError):
        TabularPreprocessor().transform(train_df)
    with pytest.raises(NotFittedError):
        _ = TabularPreprocessor().output_dim
    with pytest.raises(KeyError, match="localization"):
        fitted.transform(train_df.drop(columns=["localization"]))


def test_all_missing_age_in_train_is_still_finite(train_df) -> None:
    df = train_df.assign(age=np.nan)
    out = TabularPreprocessor().fit_transform(df)
    assert np.isfinite(out).all()


def test_from_config_matches_feature_config() -> None:
    pre = TabularPreprocessor.from_config(FeatureConfig())
    assert pre.numerical_cols == ("age",)
    assert pre.categorical_cols == ("sex", "localization")
    assert pre.add_missing_indicator


# --------------------------------------------------------------------------- #
# b) Albumentations transforms
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("is_train", [True, False], ids=["train", "eval"])
@pytest.mark.parametrize("image_size", [IMAGE_SIZE, 224])
def test_transform_output_shape_dtype(is_train: bool, image_size: int) -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(450, 600, 3), dtype=np.uint8)  # HAM10000 HxW
    out = build_transforms(image_size, is_train=is_train, seed=0)(image=image)["image"]
    assert isinstance(out, torch.Tensor)
    assert out.shape == (3, image_size, image_size)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_eval_transform_is_deterministic_and_normalized() -> None:
    image = np.full((45, 60, 3), (200, 100, 50), dtype=np.uint8)
    tf = build_transforms(IMAGE_SIZE, is_train=False)
    a, b = tf(image=image)["image"], tf(image=image)["image"]
    assert torch.equal(a, b)
    expected = (np.array([200, 100, 50]) / 255.0 - np.array(IMAGENET_MEAN)) / np.array(
        IMAGENET_STD
    )
    np.testing.assert_allclose(a.mean(dim=(1, 2)).numpy(), expected, atol=1e-3)


def test_train_transform_is_stochastic() -> None:
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(45, 60, 3), dtype=np.uint8)
    tf = build_transforms(IMAGE_SIZE, is_train=True, seed=123)
    outs = [tf(image=image)["image"] for _ in range(8)]
    assert any(not torch.equal(outs[0], o) for o in outs[1:])


def test_invalid_image_size_rejected() -> None:
    with pytest.raises(ValueError):
        build_transforms(0)


# --------------------------------------------------------------------------- #
# c) MultimodalDataset + DataLoader + class weights
# --------------------------------------------------------------------------- #
def test_dataset_item_shapes_and_dtypes(image_split) -> None:
    pre = TabularPreprocessor().fit(image_split)
    ds = MultimodalDataset(
        image_split, pre.transform(image_split), build_transforms(IMAGE_SIZE, is_train=True)
    )
    assert len(ds) == len(image_split)
    assert ds.tabular_dim == pre.output_dim

    image, tabular, label = ds[3]
    assert image.shape == (3, IMAGE_SIZE, IMAGE_SIZE) and image.dtype == torch.float32
    assert tabular.shape == (pre.output_dim,) and tabular.dtype == torch.float32
    assert label.shape == () and label.dtype == torch.int64
    assert label.item() == image_split.loc[3, "label"]


def test_dataloader_batches_are_aligned(image_split) -> None:
    pre = TabularPreprocessor().fit(image_split)
    features = pre.transform(image_split)
    ds = MultimodalDataset(
        image_split,
        features,
        build_transforms(IMAGE_SIZE, is_train=False),
        return_metadata=True,
    )
    batch_size = 4
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    seen = 0
    for images, tabular, labels, meta in loader:
        b = images.shape[0]
        assert images.shape == (b, 3, IMAGE_SIZE, IMAGE_SIZE)
        assert tabular.shape == (b, pre.output_dim)
        assert labels.shape == (b,)
        assert (images.dtype, tabular.dtype, labels.dtype) == (
            torch.float32,
            torch.float32,
            torch.int64,
        )

        rows = image_split.iloc[seen : seen + b]
        assert meta["image_id"] == rows["image_id"].tolist()
        assert meta["index"].tolist() == list(range(seen, seen + b))
        np.testing.assert_array_equal(labels.numpy(), rows["label"].to_numpy())
        np.testing.assert_array_equal(tabular.numpy(), features[seen : seen + b])

        # Each image's red channel encodes its row index -> pixels match the row too.
        red = images[:, 0].mean(dim=(1, 2)).numpy() * IMAGENET_STD[0] + IMAGENET_MEAN[0]
        expected_red = (np.arange(seen, seen + b) * COLOR_STEP) / 255.0
        np.testing.assert_allclose(red, expected_red, atol=0.02)
        seen += b
    assert seen == len(image_split)


def test_dataset_rejects_misaligned_or_bad_features(image_split) -> None:
    good = np.zeros((len(image_split), 4), dtype=np.float32)
    with pytest.raises(ValueError, match="Length mismatch"):
        MultimodalDataset(image_split, good[:-1])
    with pytest.raises(ValueError, match="2-D"):
        MultimodalDataset(image_split, good[:, 0])
    bad = good.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        MultimodalDataset(image_split, bad)
    with pytest.raises(KeyError):
        MultimodalDataset(image_split.drop(columns=["image_path"]), good)


def test_dataset_without_labels_and_without_transform(image_split) -> None:
    df = image_split.drop(columns=["label"])
    ds = MultimodalDataset(df, np.ones((len(df), 2), dtype=np.float64))
    image, tabular, label = ds[0]
    assert image.shape == (3, 45, 60) and image.dtype == torch.float32  # raw CHW in [0, 1]
    assert float(image.max()) <= 1.0
    assert tabular.dtype == torch.float32  # float64 input cast to float32
    assert label.item() == NO_LABEL


@pytest.mark.parametrize("strategy", ["inverse_freq", "inverse_sqrt_freq", "effective_num"])
def test_compute_class_weights(strategy: str) -> None:
    # Imbalanced like HAM10000; class 3 ("df") absent from this sample.
    labels = np.array([5] * 60 + [4] * 12 + [2] * 10 + [1] * 6 + [0] * 4 + [6] * 2)
    w = compute_class_weights(labels, num_classes=NUM_CLASSES, strategy=strategy)
    assert isinstance(w, torch.Tensor)
    assert w.shape == (NUM_CLASSES,) and w.dtype == torch.float32
    assert torch.isfinite(w).all() and (w > 0).all()
    assert w.mean().item() == pytest.approx(1.0, rel=1e-5)
    assert w[6] > w[0] > w[5]  # rarer classes weigh more than the majority class
    assert w[5] == w.min()


def test_compute_class_weights_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        compute_class_weights([0, 7], num_classes=NUM_CLASSES)
    with pytest.raises(ValueError):
        compute_class_weights([], num_classes=NUM_CLASSES)
    with pytest.raises(ValueError):
        compute_class_weights([0, 1], strategy="bogus")


# --------------------------------------------------------------------------- #
# Config alignment (repo configs only; no data access)
# --------------------------------------------------------------------------- #
def test_repo_train_config_aligned_with_data_config() -> None:
    cfg = load_feature_config(
        REPO_ROOT / "configs" / "train_config.yaml",
        data_config=REPO_ROOT / "configs" / "data_config.yaml",
    )
    assert cfg.image_size == 224
    assert cfg.mean == IMAGENET_MEAN and cfg.std == IMAGENET_STD
    assert cfg.batch_size > 0 and cfg.num_workers >= 0
    tf = build_transforms_from_config(cfg, is_train=True, seed=0)
    out = tf(image=np.zeros((45, 60, 3), dtype=np.uint8))["image"]
    assert out.shape == (3, 224, 224)


def test_config_mismatch_detected() -> None:
    from src.data.config import DataConfig

    with pytest.raises(ConfigMismatchError, match="image_size"):
        check_alignment(FeatureConfig(image_size=256), DataConfig(image_size=224))
