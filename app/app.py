"""Gradio web app: multimodal HAM10000 lesion classification with CAM overlay.

Run locally::

    python -m app.app                       # http://127.0.0.1:7860
    python -m app.app --artifacts-dir artifacts/multimodal --host 0.0.0.0 --port 7860

Environment variables:
    HAM_ARTIFACTS_DIR   ONNX bundle dir (default artifacts/multimodal)
    HAM_LOG_PATH        local Parquet log (default <artifacts>/production_logs.parquet)
    HF_TOKEN, HF_DATASET_REPO, HF_UPLOAD_EVERY   optional Hugging Face Dataset mirroring
    GRADIO_SERVER_NAME, GRADIO_SERVER_PORT       bind address (Docker: 0.0.0.0:7860)

Research/education demo only, **not a medical device**.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image

from app.inference import (
    CLASS_DESCRIPTIONS,
    DEFAULT_ARTIFACTS_DIR,
    LOCALIZATION_CHOICES,
    SEX_CHOICES,
    ArtifactsNotFoundError,
    ModelBundle,
    make_demo_image,
    overlay_cam,
)
from app.logging_utils import PredictionLogger

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "**Research demo, not a medical device.** Predictions come from a model trained on "
    "HAM10000 dermoscopy images and must not be used for diagnosis."
)
DEMO_INPUTS = {"age": 55.0, "age_unknown": False, "sex": "male", "localization": "back"}


def run_prediction(
    bundle: ModelBundle,
    prediction_logger: PredictionLogger | None,
    image: Image.Image | None,
    age: float | None,
    age_unknown: bool,
    sex: str | None,
    localization: str | None,
    source: str = "upload",
    cam_method: str = "eigen",
) -> tuple[dict[str, float], Image.Image, dict[str, Any]]:
    """UI-independent prediction: ``(label_dict, cam_overlay, details)``; logs the request."""
    if image is None:
        raise ValueError("Please upload a lesion image (or click 'Load synthetic demo sample').")
    if not age_unknown and age is not None:
        age = float(age)
        if not math.isfinite(age) or not 0 <= age <= 120:
            raise ValueError("Age must be between 0 and 120 (or tick 'Age unknown').")
    age_value = None if age_unknown or age is None else float(age)
    sex = sex if sex in SEX_CHOICES else "unknown"
    localization = localization if localization in LOCALIZATION_CHOICES else "unknown"

    result = bundle.predict(image, age_value, sex, localization, cam_method=cam_method)
    overlay = overlay_cam(image, result.cam)

    request_id = None
    if prediction_logger is not None:
        row = prediction_logger.log(
            PredictionLogger.build_row(
                result, age=age_value, sex=sex, localization=localization, image=image,
                source=source, model_version=bundle.model_version,
            )
        )
        request_id = row["request_id"]

    order = result.probabilities.argsort()[::-1]
    details = {
        "prediction": result.pred_dx,
        "description": CLASS_DESCRIPTIONS.get(result.pred_dx, result.pred_dx),
        "confidence": round(result.confidence, 4),
        "top3": [
            {"class": result.classes[i], "probability": round(float(result.probabilities[i]), 4)}
            for i in order[:3]
        ],
        "temperature": round(result.temperature, 4),
        "inputs": {"age": age_value, "sex": sex, "localization": localization},
        "cam_method": cam_method,
        "model_version": bundle.model_version,
        "request_id": request_id,
    }
    return result.label_dict(), overlay, details


def create_app(
    artifacts_dir: str | Path | None = None,
    *,
    bundle: ModelBundle | None = None,
    prediction_logger: PredictionLogger | None = None,
    log_path: str | Path | None = None,
) -> gr.Blocks:
    """Build the Gradio Blocks UI (does not launch a server).

    Raises:
        ArtifactsNotFoundError: if the ONNX bundle is missing (message explains how to
            create it).
    """
    artifacts_dir = Path(artifacts_dir or os.environ.get("HAM_ARTIFACTS_DIR",
                                                         DEFAULT_ARTIFACTS_DIR))
    bundle = bundle or ModelBundle(artifacts_dir)
    if prediction_logger is None:
        prediction_logger = PredictionLogger.from_env(
            log_path or os.environ.get("HAM_LOG_PATH")
            or bundle.artifacts_dir / "production_logs.parquet"
        )

    def on_predict(image, age, age_unknown, sex, localization, source):
        try:
            return run_prediction(bundle, prediction_logger, image, age, age_unknown, sex,
                                  localization, source=source or "upload")
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

    def on_demo():
        return (make_demo_image(seed=0), DEMO_INPUTS["age"], DEMO_INPUTS["age_unknown"],
                DEMO_INPUTS["sex"], DEMO_INPUTS["localization"], "demo")

    with gr.Blocks(title="HAM10000 Multimodal Lesion Classifier") as demo:
        gr.Markdown("# HAM10000 multimodal skin lesion classifier")
        gr.Markdown(
            "ConvNeXt-Tiny image features fused with clinical metadata (age, sex, site) via "
            "a gated fusion layer. Probabilities are temperature-calibrated "
            f"(T = {bundle.calibration_temperature:.3f}). The heatmap is a gradient-free "
            "EigenCAM of the last ConvNeXt stage.\n\n" + DISCLAIMER
        )
        source = gr.State("upload")
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="pil", label="Dermoscopic image",
                                 sources=["upload", "clipboard"], height=320)
                demo_btn = gr.Button("Load synthetic demo sample", variant="secondary")
                with gr.Row():
                    age = gr.Number(value=50, label="Age (years)")
                    age_unknown = gr.Checkbox(value=False, label="Age unknown")
                sex = gr.Dropdown(list(SEX_CHOICES), value="unknown", label="Sex")
                localization = gr.Dropdown(list(LOCALIZATION_CHOICES), value="unknown",
                                           label="Anatomical site")
                predict_btn = gr.Button("Classify", variant="primary")
            with gr.Column(scale=1):
                label = gr.Label(num_top_classes=len(bundle.classes),
                                 label="Calibrated class probabilities")
                cam = gr.Image(type="pil", label="CAM overlay", interactive=False, height=320)
                details = gr.JSON(label="Details")

        image.upload(lambda: "upload", outputs=source)
        demo_btn.click(on_demo, outputs=[image, age, age_unknown, sex, localization, source])
        predict_btn.click(
            on_predict,
            inputs=[image, age, age_unknown, sex, localization, source],
            outputs=[label, cam, details],
        )
        gr.Markdown(
            f"Model version `{bundle.model_version}` · classes: "
            + ", ".join(f"`{c}`" for c in bundle.classes)
            + (" · predictions are logged locally"
               + (" and mirrored to a Hugging Face Dataset" if prediction_logger.remote_enabled
                  else ""))
        )
    demo.prediction_logger = prediction_logger  # exposed for shutdown flush / tests
    demo.model_bundle = bundle
    return demo


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Launch the HAM10000 Gradio app.")
    p.add_argument("--artifacts-dir", type=Path, default=None)
    p.add_argument("--log-path", type=Path, default=None)
    p.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
    p.add_argument("--share", action="store_true", help="Create a public gradio.live link")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        demo = create_app(args.artifacts_dir, log_path=args.log_path)
    except ArtifactsNotFoundError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 1
    try:
        demo.queue(default_concurrency_limit=4).launch(
            server_name=args.host, server_port=args.port, share=args.share
        )
    finally:
        demo.prediction_logger.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
