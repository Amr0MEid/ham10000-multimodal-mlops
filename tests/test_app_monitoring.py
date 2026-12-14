"""Offline tests for the Gradio app (ONNX inference, CAM overlay, logging) and drift monitoring.

A tiny ONNX bundle (random-init ``convnext_atto`` backbone, ``pretrained=False``) is exported
into ``tmp_path`` once per module; no server is launched and nothing under ``data/`` or
``artifacts/`` is touched.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from app import app as app_module
from app.app import create_app, run_prediction
from app.inference import (
    ArtifactsNotFoundError,
    ModelBundle,
    compute_cam,
    make_demo_image,
    overlay_cam,
    preprocess_image,
    softmax,
)
from app.logging_utils import PredictionLogger
from monitoring import generate_drift_report as drift
from src.data.config import DEFAULT_CLASSES
from src.export_onnx import run_export
from src.features.tabular_prep import TabularPreprocessor
from src.models.calibration import TemperatureScaler
from src.models.factory import save_checkpoint
from src.models.multimodal import MultimodalLesionNet

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CONFIG = REPO_ROOT / "configs" / "train_config.yaml"
IMAGE_SIZE = 64
FUSION_DIM = 16
TEMPERATURE = 1.5
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory) -> Path:
    """Export a tiny but real ONNX bundle via the production export path."""
    root = tmp_path_factory.mktemp("bundle")
    art = root / "artifacts" / "multimodal"
    train_df = pd.DataFrame(
        {
            "age": [30.0, 45.0, np.nan, 60.0, 70.0, 52.0],
            "sex": ["male", "female", "male", "unknown", "female", "male"],
            "localization": ["back", "face", "trunk", "back", "lower extremity", "face"],
        }
    )
    prep = TabularPreprocessor().fit(train_df)
    prep.save(art / "tabular_prep.joblib")
    TemperatureScaler(TEMPERATURE).save(art / "calibration.json")
    kwargs = {
        "num_tabular_features": prep.output_dim, "num_classes": len(DEFAULT_CLASSES),
        "backbone": "convnext_atto", "pretrained": False, "fusion_dim": FUSION_DIM,
        "tab_hidden_dim": 16, "tab_out_dim": 8, "dropout": 0.1, "drop_path_rate": 0.0,
    }
    import torch

    torch.manual_seed(0)
    model = MultimodalLesionNet(**kwargs).eval()
    save_checkpoint(
        art / "best_model.pt", model, "multimodal", kwargs,
        {"classes": list(DEFAULT_CLASSES), "image_size": IMAGE_SIZE, "mean": MEAN, "std": STD,
         "num_tabular_features": prep.output_dim,
         "tabular_feature_names": prep.feature_names},
    )
    result = run_export(root / "artifacts", config_path=TRAIN_CONFIG)
    assert result["parity"]["passed"]
    (art / "best_model.pt").unlink()  # serving bundle = ONNX + joblib + json only
    return art


@pytest.fixture(scope="module")
def bundle(bundle_dir) -> ModelBundle:
    return ModelBundle(bundle_dir)


# --------------------------------------------------------------------------- #
# Inference core
# --------------------------------------------------------------------------- #
def test_bundle_metadata_and_prediction(bundle) -> None:
    assert bundle.classes == list(DEFAULT_CLASSES)
    assert bundle.image_size == IMAGE_SIZE
    assert bundle.temperature == pytest.approx(TEMPERATURE)

    res = bundle.predict(make_demo_image(seed=0), 55.0, "male", "back")
    assert res.probabilities.shape == (len(DEFAULT_CLASSES),)
    assert res.probabilities.sum() == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(res.probabilities, softmax(res.logits, TEMPERATURE), atol=1e-6)
    assert res.embedding.shape == (FUSION_DIM,) and np.isfinite(res.embedding).all()
    assert res.cam.shape == (IMAGE_SIZE // 32, IMAGE_SIZE // 32)
    assert 0.0 <= res.cam.min() and res.cam.max() <= 1.0
    assert res.pred_dx in DEFAULT_CLASSES and 0 < res.confidence <= 1
    assert len(res.label_dict()) == len(DEFAULT_CLASSES)


def test_missing_age_and_unknown_categories(bundle) -> None:
    res = bundle.predict(make_demo_image(seed=1), None, "unknown", "acral")  # acral unseen
    idx = bundle.preprocessor.feature_names.index("age_is_missing")
    assert res.tabular_features[idx] == 1.0
    assert np.isfinite(res.probabilities).all()


def test_preprocess_image_shape_and_normalisation() -> None:
    img = Image.new("RGB", (600, 450), color=(255, 0, 128))
    x = preprocess_image(img, IMAGE_SIZE, MEAN, STD)
    assert x.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE) and x.dtype == np.float32
    expected = (np.array([255, 0, 128]) / 255.0 - np.array(MEAN)) / np.array(STD)
    np.testing.assert_allclose(x[0].mean(axis=(1, 2)), expected, atol=1e-4)


@pytest.mark.parametrize("method", ["eigen", "mean"])
def test_compute_cam_localises_hot_spot(method: str) -> None:
    rng = np.random.default_rng(0)
    feats = rng.normal(0, 0.05, size=(32, 7, 7))
    feats[:, 2, 5] += rng.uniform(2.0, 3.0, size=32)  # strong activation at (2, 5)
    cam = compute_cam(feats[None], method)
    assert cam.shape == (7, 7) and cam.dtype == np.float32
    assert np.unravel_index(cam.argmax(), cam.shape) == (2, 5)
    assert cam.min() == pytest.approx(0.0) and cam.max() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        compute_cam(feats, "gradcam")


def test_overlay_cam_blends_heatmap() -> None:
    img = make_demo_image(seed=2)
    cam = np.zeros((2, 2), np.float32)
    cam[0, 0] = 1.0
    out = overlay_cam(img, cam, max_side=256)
    assert isinstance(out, Image.Image) and out.mode == "RGB"
    assert max(out.size) == 256
    assert not np.array_equal(np.asarray(out), np.asarray(img.resize(out.size)))


def test_missing_artifacts_give_instructions(tmp_path, capsys) -> None:
    with pytest.raises(ArtifactsNotFoundError, match="python -m src.export_onnx"):
        ModelBundle(tmp_path)
    assert app_module.main(["--artifacts-dir", str(tmp_path)]) == 1  # no server started
    assert "src.train --model-type multimodal" in capsys.readouterr().err


def test_temperature_not_applied_twice(bundle_dir, tmp_path) -> None:
    copy = Path(shutil.copytree(bundle_dir, tmp_path / "bundle"))
    meta = json.loads((copy / "onnx_export.json").read_text(encoding="utf-8"))
    meta["temperature_applied"] = True
    (copy / "onnx_export.json").write_text(json.dumps(meta), encoding="utf-8")
    b = ModelBundle(copy)
    assert b.temperature == 1.0 and b.calibration_temperature == pytest.approx(TEMPERATURE)


# --------------------------------------------------------------------------- #
# Gradio app + logging (no server launched)
# --------------------------------------------------------------------------- #
def test_create_app_and_end_to_end_prediction(bundle, tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_DATASET_REPO", raising=False)
    log_path = tmp_path / "logs" / "production_logs.parquet"
    demo = create_app(bundle=bundle, log_path=log_path)
    assert isinstance(demo, gr.Blocks)
    assert demo.prediction_logger.remote_enabled is False

    labels, overlay, details = run_prediction(
        bundle, demo.prediction_logger, make_demo_image(seed=3), 55, False, "male", "back",
        source="demo",
    )
    assert len(labels) == len(DEFAULT_CLASSES)
    assert sum(labels.values()) == pytest.approx(1.0, abs=1e-6)
    assert isinstance(overlay, Image.Image)
    assert details["prediction"] in DEFAULT_CLASSES and details["request_id"]

    run_prediction(bundle, demo.prediction_logger, make_demo_image(seed=4), None, True,
                   "female", "face")
    logs = pd.read_parquet(log_path)
    assert len(logs) == 2
    assert list(logs["source"]) == ["demo", "upload"]
    assert logs["age_is_missing"].tolist() == [False, True] and np.isnan(logs.loc[1, "age"])
    assert sum(c.startswith("emb_") for c in logs.columns) == FUSION_DIM
    assert sum(c.startswith("prob_") for c in logs.columns) == len(DEFAULT_CLASSES)
    np.testing.assert_allclose(logs.filter(like="prob_").sum(axis=1), 1.0, atol=1e-6)
    assert {"timestamp", "model_version", "pred_dx", "confidence", "image_brightness"} <= set(
        logs.columns)


def test_invalid_inputs_raise(bundle) -> None:
    with pytest.raises(ValueError, match="upload"):
        run_prediction(bundle, None, None, 50, False, "male", "back")
    with pytest.raises(ValueError, match="between 0 and 120"):
        run_prediction(bundle, None, make_demo_image(), 200, False, "male", "back")


def test_hf_upload_skipped_without_env_and_mirrored_with_env(bundle, tmp_path,
                                                             monkeypatch) -> None:
    res = bundle.predict(make_demo_image(seed=5), 40.0, "male", "back")
    row = PredictionLogger.build_row(res, age=40.0, sex="male", localization="back")

    local_only = PredictionLogger(tmp_path / "a.parquet")
    local_only.log(row)
    assert local_only.upload() is False  # gracefully skipped

    calls: list[tuple[str, dict]] = []

    class FakeApi:
        def __init__(self, token=None):
            calls.append(("init", {"token": token}))

        def create_repo(self, repo_id, **kw):
            calls.append(("create_repo", {"repo_id": repo_id, **kw}))

        def upload_file(self, **kw):
            calls.append(("upload_file", kw))

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    remote = PredictionLogger(tmp_path / "b.parquet", hf_repo="user/ham-logs",
                              hf_token="hf_test", upload_every=1)
    remote.log(row)
    remote.flush()
    kinds = [k for k, _ in calls]
    assert kinds == ["init", "create_repo", "upload_file"]
    upload = calls[-1][1]
    assert upload["repo_id"] == "user/ham-logs" and upload["repo_type"] == "dataset"
    assert isinstance(upload["path_or_fileobj"], bytes) and upload["path_or_fileobj"]


def test_serving_imports_do_not_need_torch() -> None:
    code = "import sys, app.app, app.inference; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True,
                         text=True, timeout=180, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False"


# --------------------------------------------------------------------------- #
# Drift monitoring
# --------------------------------------------------------------------------- #
def test_synthetic_drift_report_end_to_end(tmp_path) -> None:
    summary = drift.run([
        "--synthetic-if-missing",
        "--reference", str(tmp_path / "missing.parquet"),
        "--drift-dir", str(tmp_path / "drift"),
        "--output-dir", str(tmp_path / "reports"),
        "--n-samples", "150",
    ])
    html = tmp_path / "reports" / "drift_report.html"
    js = tmp_path / "reports" / "drift_summary.json"
    assert html.stat().st_size > 10_000 and js.stat().st_size > 100
    saved = json.loads(js.read_text(encoding="utf-8"))
    assert saved["mode"] == "synthetic" and saved["drift_detected"] is True
    assert {"age", "localization"} <= set(saved["tabular"]["drifted_columns"])
    assert "sex" not in saved["tabular"]["drifted_columns"]  # not shifted
    emb = saved["embeddings"]
    assert emb["domain_classifier"]["drift_detected"] is True
    assert emb["domain_classifier"]["score"] > 0.55
    assert emb["pca_components"]["drifted_count"] >= 1
    assert summary["n_current"] == 150


def test_no_embedding_drift_on_same_distribution(tmp_path) -> None:
    pop = drift.make_synthetic_reference(n=1200, seed=3)
    ref, cur = pop.iloc[:800].reset_index(drop=True), pop.iloc[800:].reset_index(drop=True)
    ref.to_parquet(tmp_path / "ref.parquet")
    cur.to_parquet(tmp_path / "cur.parquet")
    summary = drift.run(["--reference", str(tmp_path / "ref.parquet"),
                         "--current", str(tmp_path / "cur.parquet"),
                         "--output-dir", str(tmp_path / "reports"), "--subset", "embeddings"])
    assert summary["mode"] == "drift_sample"
    assert summary["embeddings"]["domain_classifier"]["drift_detected"] is False
    assert summary["tabular"]["n_columns"] == 0  # subset=embeddings


def test_generate_drift_sample_through_onnx(bundle, bundle_dir, tmp_path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rows = []
    for i in range(8):
        p = img_dir / f"ISIC_{i:07d}.jpg"
        make_demo_image(seed=i).save(p)
        rows.append({"image_id": p.stem, "image_path": p.as_posix(), "dx": "nv",
                     "age": 40.0 + i, "sex": "male", "localization": "back"})
    pd.DataFrame(rows).to_csv(tmp_path / "test.csv", index=False)
    reference = pd.DataFrame([
        PredictionLogger.build_row(bundle.predict(make_demo_image(seed=100 + i), 45.0, "male",
                                                  "back"), age=45.0, sex="male",
                                   localization="back")
        for i in range(6)
    ])
    current, method = drift.generate_drift_sample(
        reference, n=8, seed=0, artifacts_dir=bundle_dir, split_csv=tmp_path / "test.csv",
        out_dir=tmp_path / "drift",
    )
    assert method == "onnx" and len(current) == 8
    assert set(current["shift"]) == set(drift.SHIFT_TYPES)
    assert (current["age"] >= 55).all()  # +15 years metadata shift
    assert len(list((tmp_path / "drift" / "images").glob("*.jpg"))) == 8
    assert sum(c.startswith("emb_") for c in current.columns) == FUSION_DIM


def test_generate_drift_sample_falls_back_to_synthetic(tmp_path) -> None:
    ref = drift.make_synthetic_reference(n=200, seed=0)
    current, method = drift.generate_drift_sample(
        ref, n=50, artifacts_dir=tmp_path / "none", split_csv=tmp_path / "none.csv",
        out_dir=tmp_path / "drift",
    )
    assert method == "synthetic_embeddings" and len(current) == 50
    assert set(ref.filter(like="emb_").columns) == set(current.filter(like="emb_").columns)


@pytest.mark.parametrize("kind", drift.SHIFT_TYPES)
def test_perturb_image_changes_pixels(kind: str) -> None:
    img = make_demo_image(seed=7)
    out = drift.perturb_image(img, kind, np.random.default_rng(0))
    assert out.size == img.size and not np.array_equal(np.asarray(out), np.asarray(img))


def test_missing_inputs_without_synthetic_flag(tmp_path) -> None:
    assert drift.main(["--reference", str(tmp_path / "nope.parquet"),
                       "--output-dir", str(tmp_path / "r")]) == 1
    with pytest.raises(ValueError):
        drift.perturb_image(make_demo_image(), "fog", np.random.default_rng(0))
