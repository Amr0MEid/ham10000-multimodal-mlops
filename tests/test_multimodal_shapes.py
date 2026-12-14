"""Offline shape / dtype / alignment tests for the multimodal feature pipeline and models.

Synthetic DataFrames + tiny JPEGs in ``tmp_path`` only; nothing under ``data/`` is used.
All timm backbones are built with ``pretrained=False`` (no network access).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch import nn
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
from src.models.baselines import ImageOnlyConvNeXt, TabularLightGBMBaseline
from src.models.calibration import TemperatureScaler, compute_ece, negative_log_likelihood
from src.models.losses import FocalLoss, build_loss
from src.models.multimodal import GatedFusion, MultimodalLesionNet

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


# =========================================================================== #
# Stage 4: models, losses, calibration, baselines (pretrained=False, offline)
# =========================================================================== #
TAB_DIM = 12
FUSION_DIM = 32
MODEL_IMAGE_SIZE = 64  # ConvNeXt stride 32 -> 2x2 feature map
CONVNEXT_TINY_DIM = 768


def _load_train_config() -> dict:
    with (REPO_ROOT / "configs" / "train_config.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def mm_model() -> MultimodalLesionNet:
    torch.manual_seed(0)
    return MultimodalLesionNet(
        num_tabular_features=TAB_DIM,
        num_classes=NUM_CLASSES,
        pretrained=False,
        fusion_dim=FUSION_DIM,
        tab_hidden_dim=16,
        tab_out_dim=8,
        dropout=0.1,
    )


@pytest.fixture(scope="module")
def image_only_model() -> ImageOnlyConvNeXt:
    torch.manual_seed(0)
    return ImageOnlyConvNeXt(num_classes=NUM_CLASSES, pretrained=False, dropout=0.1)


def _model_batch(batch_size: int = 2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(1)
    images = torch.randn(batch_size, 3, MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, generator=g)
    tabular = torch.randn(batch_size, TAB_DIM, generator=g)
    labels = torch.arange(batch_size) % NUM_CLASSES
    return images, tabular, labels


# --------------------------------------------------------------------------- #
# a) Model forward shapes + param groups
# --------------------------------------------------------------------------- #
def test_multimodal_forward_shapes(mm_model) -> None:
    images, tabular, _ = _model_batch(3)
    mm_model.eval()
    with torch.no_grad():
        logits = mm_model(images, tabular)
        aux_logits, fused, fmap = mm_model.forward_with_aux(images, tabular)

    feat_hw = MODEL_IMAGE_SIZE // 32
    assert logits.shape == (3, NUM_CLASSES)
    assert aux_logits.shape == (3, NUM_CLASSES)
    assert fused.shape == (3, FUSION_DIM)
    assert fmap.shape == (3, CONVNEXT_TINY_DIM, feat_hw, feat_hw)
    assert torch.allclose(logits, aux_logits)
    for t in (logits, fused, fmap):
        assert t.dtype == torch.float32 and torch.isfinite(t).all()


def test_image_only_forward_shapes(image_only_model) -> None:
    images, tabular, _ = _model_batch(2)
    image_only_model.eval()
    with torch.no_grad():
        logits = image_only_model(images)
        logits_ignoring_tab = image_only_model(images, tabular)
        aux_logits, emb, fmap = image_only_model.forward_with_aux(images)
    assert logits.shape == (2, NUM_CLASSES)
    assert torch.allclose(logits, logits_ignoring_tab)
    assert torch.allclose(logits, aux_logits)
    assert emb.shape == (2, CONVNEXT_TINY_DIM)
    assert fmap.shape == (2, CONVNEXT_TINY_DIM, 2, 2)
    assert torch.isfinite(logits).all()


def test_gated_fusion_gate_is_a_valid_mixture() -> None:
    torch.manual_seed(0)
    fusion = GatedFusion(img_dim=10, tab_dim=4, fusion_dim=8, dropout=0.0)
    fused, gate = fusion(torch.randn(5, 10), torch.randn(5, 4), return_gate=True)
    assert fused.shape == (5, 8) and gate.shape == (5, 8)
    assert ((gate > 0) & (gate < 1)).all()


def _assert_groups_partition_and_get_grads(model: nn.Module, groups: list[dict]) -> None:
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    grouped = [id(p) for g in groups for p in g["params"]]
    assert len(grouped) == len(set(grouped)), "a parameter appears in two groups"
    assert set(grouped) == trainable, "param groups must cover all trainable params"
    for g in groups:
        grads = [p.grad for p in g["params"]]
        assert all(gr is not None for gr in grads), f"missing grads in {g['name']}"
        assert all(torch.isfinite(gr).all() for gr in grads), f"non-finite grads in {g['name']}"
        assert sum(float(gr.abs().sum()) for gr in grads) > 0, f"zero grads in {g['name']}"


def test_multimodal_param_groups_differential_lr_and_gradients(mm_model) -> None:
    groups = mm_model.get_param_groups(backbone_lr=1e-5, head_lr=1e-3, weight_decay=0.05)
    by_name = {g["name"]: g for g in groups}
    assert set(by_name) == {"backbone", "backbone_no_decay", "head", "head_no_decay"}
    assert by_name["backbone"]["lr"] == by_name["backbone_no_decay"]["lr"] == 1e-5
    assert by_name["head"]["lr"] == by_name["head_no_decay"]["lr"] == 1e-3
    assert by_name["backbone_no_decay"]["weight_decay"] == 0.0
    assert by_name["head"]["weight_decay"] == 0.05

    images, tabular, labels = _model_batch(2)
    mm_model.train()
    mm_model.zero_grad(set_to_none=True)
    F.cross_entropy(mm_model(images, tabular), labels).backward()
    _assert_groups_partition_and_get_grads(mm_model, groups)

    optimizer = torch.optim.AdamW(groups)  # groups are directly usable by an optimizer
    optimizer.step()
    mm_model.zero_grad(set_to_none=True)


def test_image_only_param_groups_and_gradients(image_only_model) -> None:
    groups = image_only_model.get_param_groups(backbone_lr=1e-5, head_lr=1e-3)
    images, _, labels = _model_batch(2)
    image_only_model.train()
    image_only_model.zero_grad(set_to_none=True)
    F.cross_entropy(image_only_model(images), labels).backward()
    _assert_groups_partition_and_get_grads(image_only_model, groups)
    image_only_model.zero_grad(set_to_none=True)


def test_freeze_backbone_removes_backbone_groups(mm_model) -> None:
    mm_model.freeze_backbone(True)
    try:
        names = {g["name"] for g in mm_model.get_param_groups(1e-5, 1e-3)}
        assert names == {"head", "head_no_decay"}
    finally:
        mm_model.freeze_backbone(False)


def test_models_build_from_repo_config_offline() -> None:
    cfg = _load_train_config()
    assert cfg["model"]["backbone"] == "convnext_tiny" and cfg["model"]["pretrained"] is True
    model = MultimodalLesionNet.from_config(cfg, num_tabular_features=TAB_DIM, pretrained=False)
    assert model.num_classes == cfg["model"]["num_classes"] == NUM_CLASSES
    assert model.fusion_dim == cfg["model"]["fusion_dim"]
    model.eval()
    images, tabular, _ = _model_batch(1)  # batch size 1 works (LayerNorm, no BatchNorm)
    with torch.no_grad():
        assert model(images, tabular).shape == (1, NUM_CLASSES)


# --------------------------------------------------------------------------- #
# b) Losses
# --------------------------------------------------------------------------- #
def _logits_and_targets(n: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(2)
    logits = (3 * torch.randn(n, NUM_CLASSES, generator=g)).requires_grad_(True)
    return logits, torch.arange(n) % NUM_CLASSES


def _class_weights() -> torch.Tensor:
    labels = np.array([5] * 60 + [4] * 12 + [2] * 10 + [1] * 6 + [0] * 4 + [6] * 2 + [3] * 1)
    return compute_class_weights(labels, NUM_CLASSES, strategy="inverse_sqrt_freq")


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "class_weighted"])
def test_focal_loss_finite_scalar_with_gradients(weighted: bool) -> None:
    logits, targets = _logits_and_targets()
    loss = FocalLoss(gamma=2.0, alpha=_class_weights() if weighted else None)(logits, targets)
    assert loss.ndim == 0 and torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_focal_loss_gamma_zero_matches_cross_entropy() -> None:
    logits, targets = _logits_and_targets()
    w = _class_weights()
    assert torch.allclose(FocalLoss(gamma=0.0)(logits, targets), F.cross_entropy(logits, targets))
    assert torch.allclose(
        FocalLoss(gamma=0.0, alpha=w, reduction="sum")(logits, targets),
        F.cross_entropy(logits, targets, weight=w, reduction="sum"),
    )


def test_focal_loss_down_weights_easy_examples() -> None:
    easy = torch.tensor([[8.0, 0, 0, 0, 0, 0, 0]])
    hard = torch.tensor([[0.0, 0, 0, 0, 0, 0, 0]])
    target = torch.tensor([0])
    focal, ce = FocalLoss(gamma=2.0), nn.CrossEntropyLoss()
    assert focal(easy, target) / ce(easy, target) < focal(hard, target) / ce(hard, target)
    assert (FocalLoss(reduction="none")(easy.repeat(3, 1), target.repeat(3))).shape == (3,)


def test_focal_loss_is_stable_for_extreme_logits() -> None:
    logits = torch.tensor([[1e4, -1e4, 0, 0, 0, 0, 0], [-1e4, 1e4, 0, 0, 0, 0, 0]])
    logits.requires_grad_(True)
    loss = FocalLoss(gamma=2.0)(logits, torch.tensor([0, 0]))  # one perfect, one awful
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("loss_type", ["focal", "weighted_ce"])
@pytest.mark.parametrize("use_weights", [False, True], ids=["no_weights", "weights"])
def test_build_loss_variants(loss_type: str, use_weights: bool) -> None:
    cfg = {"loss": {"type": loss_type, "focal_gamma": 2.0, "use_class_weights": use_weights}}
    criterion = build_loss(cfg, class_weights=_class_weights() if use_weights else None)
    assert isinstance(criterion, FocalLoss if loss_type == "focal" else nn.CrossEntropyLoss)
    logits, targets = _logits_and_targets()
    loss = criterion(logits, targets)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_build_loss_from_repo_config_and_errors() -> None:
    cfg = _load_train_config()
    criterion = build_loss(cfg, class_weights=_class_weights())
    assert isinstance(criterion, FocalLoss)
    assert criterion.gamma == cfg["loss"]["focal_gamma"] == 2.0
    assert criterion.alpha is not None and criterion.alpha.shape == (NUM_CLASSES,)

    with pytest.raises(ValueError, match="class_weights"):
        build_loss({"type": "focal", "use_class_weights": True})
    with pytest.raises(ValueError, match="loss type"):
        build_loss({"type": "hinge"})


# --------------------------------------------------------------------------- #
# c) Calibration
# --------------------------------------------------------------------------- #
def _synthetic_logits(scale: float, n: int = 3000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Labels sampled from softmax(true_logits); returned logits = true_logits * scale.
    scale > 1 -> over-confident, scale < 1 -> under-confident."""
    rng = np.random.default_rng(seed)
    true_logits = rng.normal(0.0, 2.0, size=(n, NUM_CLASSES))
    p = np.exp(true_logits - true_logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    labels = np.array([rng.choice(NUM_CLASSES, p=row) for row in p])
    return true_logits * scale, labels


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


@pytest.mark.parametrize(
    ("scale", "expect_t_above_one"), [(3.0, True), (0.4, False)], ids=["over", "under"]
)
def test_temperature_scaling_improves_miscalibrated_logits(
    scale: float, expect_t_above_one: bool
) -> None:
    logits, labels = _synthetic_logits(scale)
    ece_before = compute_ece(_softmax(logits), labels, n_bins=15).ece
    nll_before = negative_log_likelihood(logits, labels)

    scaler = TemperatureScaler().fit(logits, labels, max_iter=100, lr=0.01)
    calibrated = scaler.predict_proba(logits)
    ece_after = compute_ece(calibrated, labels, n_bins=15).ece
    nll_after = negative_log_likelihood(scaler.transform(logits), labels)

    assert np.isfinite(scaler.temperature) and scaler.temperature > 0
    assert (scaler.temperature > 1.0) is expect_t_above_one
    assert scaler.temperature == pytest.approx(scale, rel=0.25)  # recovers the distortion
    assert nll_after <= nll_before + 1e-9 and np.isfinite(nll_after)
    assert scaler.nll_after_ == pytest.approx(nll_after, rel=1e-6)
    assert ece_after <= ece_before and 0.0 <= ece_after <= 1.0
    np.testing.assert_array_equal(calibrated.argmax(1), logits.argmax(1))  # accuracy kept


def test_temperature_scaler_types_and_save_load(tmp_path) -> None:
    logits, labels = _synthetic_logits(2.0, n=500)
    scaler = TemperatureScaler().fit(torch.from_numpy(logits), torch.from_numpy(labels))

    t_logits = torch.from_numpy(logits).float()
    assert isinstance(scaler.transform(t_logits), torch.Tensor)
    assert isinstance(scaler.transform(logits), np.ndarray)
    probs_t = scaler.predict_proba(t_logits)
    assert torch.allclose(probs_t.sum(1), torch.ones(len(logits)), atol=1e-5)
    assert torch.allclose(scaler(t_logits), t_logits / scaler.temperature)

    loaded = TemperatureScaler.load(scaler.save(tmp_path / "temperature.json"))
    assert loaded.temperature == pytest.approx(scaler.temperature)
    np.testing.assert_allclose(loaded.predict_proba(logits), scaler.predict_proba(logits))

    with pytest.raises(ValueError):
        TemperatureScaler(temperature=0.0)


def test_compute_ece_bounds_and_bins() -> None:
    n, n_bins = 200, 15
    labels = np.arange(n) % NUM_CLASSES
    perfect = np.eye(NUM_CLASSES)[labels]
    wrong = np.eye(NUM_CLASSES)[(labels + 1) % NUM_CLASSES]
    assert compute_ece(perfect, labels, n_bins).ece == pytest.approx(0.0)
    assert compute_ece(wrong, labels, n_bins).ece == pytest.approx(1.0)

    rng = np.random.default_rng(0)
    res = compute_ece(_softmax(rng.normal(size=(n, NUM_CLASSES))), labels, n_bins)
    assert 0.0 <= res.ece <= 1.0 and 0.0 <= res.mce <= 1.0
    assert res.bin_edges.shape == (n_bins + 1,)
    assert res.bin_confidences.shape == res.bin_accuracies.shape == res.bin_counts.shape
    assert res.bin_counts.shape == (n_bins,) and res.bin_counts.sum() == n
    assert np.all((res.bin_accuracies >= 0) & (res.bin_accuracies <= 1))


def test_compute_ece_known_value() -> None:
    probs = np.array([[0.9, 0.1], [0.9, 0.1]])  # both conf 0.9, one correct -> acc 0.5
    res = compute_ece(probs, np.array([0, 1]), n_bins=10)
    assert res.ece == pytest.approx(0.4)
    assert res.bin_counts[8] == 2  # 0.9 falls in (0.8, 0.9]


# --------------------------------------------------------------------------- #
# d) Tabular LightGBM baseline
# --------------------------------------------------------------------------- #
_SMALL_LGBM = {"n_estimators": 30, "min_child_samples": 2, "num_leaves": 7, "n_jobs": 1}


def _tabular_data(n_per_class: int = 20, drop_class: int | None = None, seed: int = 0):
    rng = np.random.default_rng(seed)
    classes = [c for c in range(NUM_CLASSES) if c != drop_class]
    y = np.repeat(classes, n_per_class)
    X = rng.normal(size=(len(y), 6)).astype(np.float32)
    X[:, 0] += y * 1.5  # learnable signal
    return X, y


def test_lightgbm_baseline_fit_predict_save_load(tmp_path) -> None:
    X, y = _tabular_data()
    X_val, y_val = _tabular_data(n_per_class=5, seed=1)
    model = TabularLightGBMBaseline(NUM_CLASSES, params=_SMALL_LGBM, early_stopping_rounds=10)
    model.fit(X, y, X_val, y_val)

    proba = model.predict_proba(X_val)
    assert proba.shape == (len(X_val), NUM_CLASSES)
    assert np.isfinite(proba).all() and (proba >= 0).all()
    np.testing.assert_allclose(proba.sum(1), 1.0, atol=1e-6)
    preds = model.predict(X_val)
    assert preds.shape == (len(X_val),) and set(preds) <= set(range(NUM_CLASSES))
    assert (model.predict(X) == y).mean() > 0.5  # far above 1/7 chance

    loaded = TabularLightGBMBaseline.load(model.save(tmp_path / "lgbm.joblib"))
    np.testing.assert_allclose(loaded.predict_proba(X_val), proba)


def test_lightgbm_baseline_handles_absent_class_and_unfitted() -> None:
    X, y = _tabular_data(drop_class=3)
    model = TabularLightGBMBaseline(NUM_CLASSES, params=_SMALL_LGBM).fit(X, y)
    proba = model.predict_proba(X[:10])
    assert proba.shape == (10, NUM_CLASSES)
    assert (proba[:, 3] == 0).all()
    np.testing.assert_allclose(proba.sum(1), 1.0, atol=1e-6)

    with pytest.raises(RuntimeError):
        TabularLightGBMBaseline().predict_proba(X)


def test_baselines_build_from_repo_config() -> None:
    cfg = _load_train_config()
    lgbm = TabularLightGBMBaseline.from_config(cfg)
    assert lgbm.params["n_estimators"] == cfg["baseline"]["tabular_lightgbm"]["params"][
        "n_estimators"
    ]
    assert lgbm.early_stopping_rounds == cfg["baseline"]["tabular_lightgbm"][
        "early_stopping_rounds"
    ]
    img = ImageOnlyConvNeXt.from_config(cfg, pretrained=False)
    assert img.num_classes == NUM_CLASSES and img.img_dim == CONVNEXT_TINY_DIM
    assert cfg["calibration"]["n_bins"] == 15 and cfg["calibration"]["max_iter"] == 100
