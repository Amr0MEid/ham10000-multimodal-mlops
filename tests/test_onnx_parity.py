"""Offline tests for dual-input ONNX export + an end-to-end train -> evaluate -> export smoke.

* Backbones are always ``pretrained=False`` (no network; see ``conftest.py``).
* All data is synthetic (tiny JPEGs in ``tmp_path``); nothing under ``data/`` or
  ``artifacts/`` is read or written.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import pytest
import torch
from PIL import Image

from src import evaluate as evaluate_cli
from src import train as train_cli
from src.data.config import DEFAULT_CLASSES, DataConfig
from src.data.split import split_ham10000
from src.evaluate import EvalOptions, run_evaluation
from src.export_onnx import (
    INPUT_NAMES,
    OUTPUT_NAMES,
    OnnxExportWrapper,
    ParityError,
    check_onnx,
    create_session,
    export_onnx,
    run_export,
    verify_parity,
)
from src.models.multimodal import MultimodalLesionNet
from src.train import TrainOptions, run_training

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CONFIG = REPO_ROOT / "configs" / "train_config.yaml"
DATA_CONFIG = REPO_ROOT / "configs" / "data_config.yaml"
IMAGE_SIZE = 64          # ConvNeXt stride 32 -> 2x2 CAM grid
TAB_DIM = 12
FUSION_DIM = 32
ATOL = 1e-5
NUM_CLASSES = len(DEFAULT_CLASSES)


# --------------------------------------------------------------------------- #
# a-c) Export, dynamic batch, parity on a random-init ConvNeXt-Tiny
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def onnx_model(tmp_path_factory) -> tuple[MultimodalLesionNet, Path]:
    torch.manual_seed(0)
    model = MultimodalLesionNet(
        num_tabular_features=TAB_DIM, pretrained=False, fusion_dim=FUSION_DIM, dropout=0.1
    ).eval()
    path = export_onnx(
        model,
        tmp_path_factory.mktemp("onnx") / "model.onnx",
        IMAGE_SIZE,
        TAB_DIM,
        metadata={"classes": json.dumps(list(DEFAULT_CLASSES))},
    )
    return model, path


def test_export_passes_full_onnx_checker(onnx_model) -> None:
    _, path = onnx_model
    proto = check_onnx(path)  # onnx.checker.check_model(..., full_check=True)
    assert [i.name for i in proto.graph.input] == list(INPUT_NAMES)
    assert [o.name for o in proto.graph.output] == list(OUTPUT_NAMES)
    for value in list(proto.graph.input) + list(proto.graph.output):
        assert value.type.tensor_type.shape.dim[0].dim_param == "batch", value.name
        assert value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    meta = {p.key: p.value for p in proto.metadata_props}
    assert json.loads(meta["classes"]) == list(DEFAULT_CLASSES)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_dynamic_batch_sizes_run_in_onnxruntime(onnx_model, batch_size: int) -> None:
    _, path = onnx_model
    session = create_session(path)
    feeds = {
        "image": np.random.default_rng(0)
        .standard_normal((batch_size, 3, IMAGE_SIZE, IMAGE_SIZE))
        .astype(np.float32),
        "tabular": np.random.default_rng(1).standard_normal((batch_size, TAB_DIM)).astype(
            np.float32
        ),
    }
    logits, emb, cam = session.run(list(OUTPUT_NAMES), feeds)
    hw = IMAGE_SIZE // 32
    assert logits.shape == (batch_size, NUM_CLASSES)
    assert emb.shape == (batch_size, FUSION_DIM)
    assert cam.shape == (batch_size, 768, hw, hw)
    assert all(np.isfinite(o).all() and o.dtype == np.float32 for o in (logits, emb, cam))


def test_numerical_parity_all_outputs(onnx_model) -> None:
    model, path = onnx_model
    result = verify_parity(model, path, IMAGE_SIZE, TAB_DIM, batch_sizes=(1, 3), atol=ATOL)
    assert result["passed"]
    assert set(result["max_abs_diff"]) == set(OUTPUT_NAMES)
    assert set(result["per_batch"]) == {"1", "3"}
    for name, diff in result["max_abs_diff"].items():
        assert diff < ATOL, f"{name}: {diff}"


def test_parity_failure_is_reported(onnx_model) -> None:
    model, path = onnx_model
    with pytest.raises(ParityError):
        verify_parity(model, path, IMAGE_SIZE, TAB_DIM, batch_sizes=(1,), atol=0.0)


def test_wrapper_temperature_only_scales_logits(onnx_model) -> None:
    model, _ = onnx_model
    image, tabular = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE), torch.randn(2, TAB_DIM)
    with torch.no_grad():
        raw = OnnxExportWrapper(model)(image, tabular)
        scaled = OnnxExportWrapper(model, temperature=2.0)(image, tabular)
    assert torch.allclose(scaled[0], raw[0] / 2.0, atol=1e-6)
    assert torch.equal(scaled[1], raw[1]) and torch.equal(scaled[2], raw[2])
    with pytest.raises(ValueError):
        OnnxExportWrapper(model, temperature=0.0)


# --------------------------------------------------------------------------- #
# d) End-to-end smoke: split -> train -> evaluate -> export (offline, tiny)
# --------------------------------------------------------------------------- #
def _make_raw_dataset(root: Path, lesions_per_class: int = 6, seed: int = 0) -> DataConfig:
    """HAM10000-like raw folder; colour depends on class so models can learn a little."""
    rng = np.random.default_rng(seed)
    raw = root / "raw"
    img_dir = raw / "HAM10000_images_part_1"
    img_dir.mkdir(parents=True)
    rows, k = [], 0
    for ci, dx in enumerate(DEFAULT_CLASSES):
        for li in range(lesions_per_class):
            for _ in range(1 + (li % 2)):  # 1-2 images per lesion
                image_id = f"ISIC_{k:07d}"
                color = (30 * ci, 255 - 30 * ci, int(rng.integers(0, 255)))
                Image.new("RGB", (48, 36), color=color).save(img_dir / f"{image_id}.jpg")
                rows.append(
                    {
                        "lesion_id": f"HAM_{ci}{li:04d}",
                        "image_id": image_id,
                        "dx": dx,
                        "dx_type": "histo",
                        "age": float(rng.integers(20, 80)) if k % 7 else np.nan,
                        "sex": ("male", "female", "unknown")[k % 3],
                        "localization": ("back", "face", "trunk", "lower extremity")[k % 4],
                    }
                )
                k += 1
    pd.DataFrame(rows).to_csv(raw / "HAM10000_metadata.csv", index=False)
    return DataConfig(raw_dir=raw, processed_dir=root / "processed")


@pytest.fixture(scope="module")
def e2e_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("e2e")
    split_ham10000(_make_raw_dataset(root))  # writes processed/{train,val,test}.csv
    return root


def _train_opts(root: Path, model_type: str) -> TrainOptions:
    return TrainOptions(
        model_type=model_type,
        config_path=TRAIN_CONFIG,
        data_config_path=DATA_CONFIG,
        data_dir=root / "processed",
        artifacts_dir=root / "artifacts",
        epochs=1,
        device="cpu",
        batch_size=8,
        num_workers=0,
        image_size=IMAGE_SIZE,
        pretrained=False,
        tracking="none",
        seed=0,
    )


def _eval_opts(root: Path, model_type: str) -> EvalOptions:
    return EvalOptions(
        model_type=model_type,
        config_path=TRAIN_CONFIG,
        data_config_path=DATA_CONFIG,
        data_dir=root / "processed",
        artifacts_dir=root / "artifacts",
        device="cpu",
        batch_size=16,
        num_workers=0,
        tracking="none",
    )


def _assert_eval_outputs(art: Path, report: dict) -> None:
    for name in ("eval_report.json", "confusion_matrix.png", "reliability_diagram.png",
                 "predictions.csv"):
        assert (art / name).is_file() and (art / name).stat().st_size > 0, name
    assert set(report["splits"]) == {"val", "test"}
    for split in ("val", "test"):
        m = report["splits"][split]["metrics"]
        cal = report["splits"][split]["calibration"]
        for key in ("macro_f1", "balanced_accuracy", "weighted_f1", "accuracy"):
            assert 0.0 <= m[key] <= 1.0, key
        assert m["pr_auc_ovr_macro"] is None or 0.0 <= m["pr_auc_ovr_macro"] <= 1.0
        assert 0.0 <= cal["ece_pre"] <= 1.0 and 0.0 <= cal["ece_post"] <= 1.0
        assert np.isfinite(m["nll"]) and set(m["per_class"]) == set(DEFAULT_CLASSES)
    saved = json.loads((art / "eval_report.json").read_text(encoding="utf-8"))
    assert saved["headline"] == report["headline"]


def test_end_to_end_multimodal_train_evaluate_export(e2e_root) -> None:
    art = e2e_root / "artifacts" / "multimodal"

    # --- train -----------------------------------------------------------
    summary = run_training(_train_opts(e2e_root, "multimodal"))
    for name in ("best_model.pt", "tabular_prep.joblib", "calibration.json",
                 "train_summary.json"):
        assert (art / name).is_file(), name
    assert summary["epochs_run"] == 1 and summary["best_epoch"] == 1
    assert summary["temperature"] > 0
    ckpt = torch.load(art / "best_model.pt", map_location="cpu", weights_only=True)
    assert ckpt["model_type"] == "multimodal"
    assert ckpt["metadata"]["image_size"] == IMAGE_SIZE
    assert ckpt["model_kwargs"]["pretrained"] is False

    # --- evaluate --------------------------------------------------------
    report = run_evaluation(_eval_opts(e2e_root, "multimodal"))
    _assert_eval_outputs(art, report)
    ref_path = e2e_root / "processed" / "reference_embeddings.parquet"
    assert ref_path.is_file()
    ref = pd.read_parquet(ref_path)
    n_train = len(pd.read_csv(e2e_root / "processed" / "train.csv"))
    n_val = len(pd.read_csv(e2e_root / "processed" / "val.csv"))
    assert len(ref) == n_train + n_val
    assert set(ref["split"]) == {"train", "val"}
    assert {"image_id", "dx", "label", "pred_label", "confidence", "age", "sex",
            "localization"} <= set(ref.columns)
    assert sum(c.startswith("prob_") for c in ref.columns) == NUM_CLASSES
    fusion_dim = ckpt["model_kwargs"]["fusion_dim"]
    assert sum(c.startswith("emb_") for c in ref.columns) == fusion_dim
    np.testing.assert_allclose(ref.filter(like="prob_").sum(axis=1), 1.0, atol=1e-5)

    # --- export ----------------------------------------------------------
    result = run_export(e2e_root / "artifacts", config_path=TRAIN_CONFIG)
    assert Path(result["onnx_path"]).is_file()
    assert result["parity"]["passed"]
    assert all(d < ATOL for d in result["parity"]["max_abs_diff"].values())
    meta = json.loads((art / "onnx_export.json").read_text(encoding="utf-8"))
    assert meta["image_size"] == IMAGE_SIZE and meta["temperature_applied"] is False
    assert len(meta["tabular_feature_names"]) == meta["num_tabular_features"]


def test_image_only_train_and_evaluate(e2e_root) -> None:
    art = e2e_root / "artifacts" / "image_only"
    summary = run_training(_train_opts(e2e_root, "image_only"))
    assert (art / "best_model.pt").is_file() and summary["epochs_run"] == 1
    report = run_evaluation(_eval_opts(e2e_root, "image_only"))
    _assert_eval_outputs(art, report)
    assert (art / "reference_embeddings.parquet").is_file()  # not the multimodal reference


def test_tabular_lgbm_via_cli(e2e_root, capsys) -> None:
    common = [
        "--model-type", "tabular_lgbm",
        "--config", str(TRAIN_CONFIG),
        "--data-config", str(DATA_CONFIG),
        "--data-dir", str(e2e_root / "processed"),
        "--artifacts-dir", str(e2e_root / "artifacts"),
    ]
    assert train_cli.main([*common, "--tracking", "none"]) == 0
    art = e2e_root / "artifacts" / "tabular_lgbm"
    for name in ("tabular_prep.joblib", "lgbm_baseline.joblib", "train_summary.json"):
        assert (art / name).is_file(), name
    assert evaluate_cli.main(common) == 0
    report = json.loads((art / "eval_report.json").read_text(encoding="utf-8"))
    _assert_eval_outputs(art, report)
    out = capsys.readouterr().out
    assert '"val_macro_f1"' in out and '"test"' in out  # train + evaluate CLI summaries


def test_evaluate_without_training_gives_clear_error(tmp_path) -> None:
    opts = EvalOptions(model_type="multimodal", config_path=TRAIN_CONFIG,
                       data_config_path=DATA_CONFIG, data_dir=tmp_path,
                       artifacts_dir=tmp_path / "artifacts", tracking="none")
    with pytest.raises(FileNotFoundError, match="python -m src.train"):
        run_evaluation(opts)
