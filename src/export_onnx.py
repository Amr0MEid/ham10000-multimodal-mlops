"""Dual-input ONNX export of ``MultimodalLesionNet`` with onnxruntime parity checks.

Graph signature::

    inputs : image   float32 (batch, 3, H, W)   -- ImageNet-normalised
             tabular float32 (batch, D_tab)     -- TabularPreprocessor output
    outputs: logits       float32 (batch, 7)    -- raw logits (or logits / T, see below)
             embeddings   float32 (batch, fusion_dim)
             cam_features float32 (batch, 768, H/32, W/32)  -- last ConvNeXt stage (CAM)

Temperature: by default the exported ``logits`` are **uncalibrated**; apply
``softmax(logits / T)`` with ``T`` from ``onnx_export.json`` / ``calibration.json``.
With ``--apply-temperature`` the division is baked into the graph and
``onnx_export.json`` records ``temperature_applied: true`` (then use ``softmax(logits)``).

Example::

    python -m src.export_onnx --artifacts-dir artifacts
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from src.features.tabular_prep import TabularPreprocessor
from src.models.calibration import TemperatureScaler
from src.models.factory import load_checkpoint
from src.models.multimodal import MultimodalLesionNet
from src.pipeline import DEFAULT_TRAIN_CONFIG, load_yaml, write_json

logger = logging.getLogger(__name__)

INPUT_NAMES: tuple[str, str] = ("image", "tabular")
OUTPUT_NAMES: tuple[str, str, str] = ("logits", "embeddings", "cam_features")
DEFAULT_OPSET = 18
DEFAULT_ATOL = 1e-5
METADATA_FILE = "onnx_export.json"


class ParityError(AssertionError):
    """Raised when PyTorch and onnxruntime outputs differ by more than ``atol``."""


class OnnxExportWrapper(nn.Module):
    """``(image, tabular) -> (logits, embeddings, cam_features)`` for export.

    If ``temperature`` is given, ``logits`` are divided by it inside the graph.
    """

    def __init__(self, model: MultimodalLesionNet, temperature: float | None = None) -> None:
        super().__init__()
        if temperature is not None and temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.model = model
        self.temperature = temperature
        self.register_buffer(
            "inv_temperature", torch.tensor(1.0 / temperature if temperature else 1.0)
        )

    def forward(
        self, image: torch.Tensor, tabular: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, embeddings, cam = self.model.forward_with_aux(image, tabular)
        if self.temperature is not None:
            logits = logits * self.inv_temperature
        return logits, embeddings, cam


def export_onnx(
    model: MultimodalLesionNet,
    output_path: str | Path,
    image_size: int,
    num_tabular_features: int,
    *,
    temperature: float | None = None,
    opset: int = DEFAULT_OPSET,
    dynamic_batch: bool = True,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Export with the torch.export-based exporter, embed metadata, run the full checker."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = OnnxExportWrapper(model.eval(), temperature).eval().cpu()
    example = (
        torch.randn(2, 3, image_size, image_size),
        torch.randn(2, num_tabular_features),
    )
    dynamic_shapes = None
    if dynamic_batch:
        batch = torch.export.Dim("batch", min=1, max=4096)
        dynamic_shapes = {"image": {0: batch}, "tabular": {0: torch.export.Dim.AUTO}}

    with torch.no_grad():
        program = torch.onnx.export(
            wrapper,
            example,
            input_names=list(INPUT_NAMES),
            output_names=list(OUTPUT_NAMES),
            opset_version=opset,
            dynamo=True,
            dynamic_shapes=dynamic_shapes,
            external_data=False,
            verbose=False,
        )
    proto = program.model_proto
    for key, value in (metadata or {}).items():
        entry = proto.metadata_props.add()
        entry.key, entry.value = str(key), str(value)
    onnx.save_model(proto, output_path.as_posix())
    check_onnx(output_path)
    logger.info("Exported ONNX model -> %s (%.1f MB)", output_path,
                output_path.stat().st_size / 2**20)
    return output_path


def check_onnx(path: str | Path) -> onnx.ModelProto:
    """Load + ``onnx.checker.check_model(full_check=True)`` (includes shape inference)."""
    proto = onnx.load(Path(path).as_posix())
    onnx.checker.check_model(proto, full_check=True)
    return proto


def create_session(path: str | Path) -> ort.InferenceSession:
    return ort.InferenceSession(Path(path).as_posix(), providers=["CPUExecutionProvider"])


def verify_parity(
    model: MultimodalLesionNet,
    onnx_path: str | Path,
    image_size: int,
    num_tabular_features: int,
    *,
    temperature: float | None = None,
    batch_sizes: Sequence[int] = (1, 3),
    atol: float = DEFAULT_ATOL,
    seed: int = 0,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Compare PyTorch vs onnxruntime on random inputs for every batch size and output.

    Returns ``{"atol", "passed", "max_abs_diff": {output: float}, "per_batch": {...}}``.
    """
    wrapper = OnnxExportWrapper(model.eval(), temperature).eval().cpu()
    session = create_session(onnx_path)
    gen = torch.Generator().manual_seed(seed)
    per_batch: dict[str, dict[str, float]] = {}
    worst = dict.fromkeys(OUTPUT_NAMES, 0.0)
    for b in batch_sizes:
        image = torch.randn(b, 3, image_size, image_size, generator=gen)
        tabular = torch.randn(b, num_tabular_features, generator=gen)
        with torch.no_grad():
            ref = [t.numpy() for t in wrapper(image, tabular)]
        got = session.run(list(OUTPUT_NAMES), {"image": image.numpy(), "tabular": tabular.numpy()})
        diffs = {}
        for name, r, g in zip(OUTPUT_NAMES, ref, got, strict=True):
            if r.shape != g.shape:
                raise ParityError(f"{name}: shape {g.shape} != torch {r.shape} (batch {b})")
            diffs[name] = float(np.max(np.abs(r - g)))
            worst[name] = max(worst[name], diffs[name])
        per_batch[str(b)] = diffs
    passed = all(v < atol for v in worst.values())
    result = {"atol": atol, "passed": passed, "max_abs_diff": worst, "per_batch": per_batch}
    if raise_on_fail and not passed:
        raise ParityError(f"ONNX parity failed (atol={atol}): {worst}")
    return result


def run_export(
    artifacts_dir: str | Path | None = None,
    *,
    config_path: str | Path = DEFAULT_TRAIN_CONFIG,
    output: str | Path | None = None,
    apply_temperature: bool | None = None,
    opset: int | None = None,
    atol: float | None = None,
) -> dict[str, Any]:
    """Export ``artifacts/multimodal/best_model.pt`` to ONNX + parity check + metadata."""
    cfg = load_yaml(config_path)
    onnx_cfg = dict((cfg.get("export", {}) or {}).get("onnx", {}) or {})
    art = Path(artifacts_dir or cfg.get("artifacts_dir", "artifacts")) / "multimodal"
    ckpt_path = art / "best_model.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"{ckpt_path} not found. Train first: python -m src.train --model-type multimodal"
        )
    model, ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    meta = ckpt["metadata"]
    image_size = int(meta["image_size"])
    n_tab = int(meta["num_tabular_features"])

    cal_path = art / "calibration.json"
    temperature = TemperatureScaler.load(cal_path).temperature if cal_path.is_file() else 1.0
    apply_t = bool(onnx_cfg.get("apply_temperature", False)
                   if apply_temperature is None else apply_temperature)
    graph_t = temperature if apply_t else None
    out_path = Path(output or art / onnx_cfg.get("filename", "model.onnx"))
    atol = float(atol if atol is not None else onnx_cfg.get("parity_atol", DEFAULT_ATOL))
    opset = int(opset or onnx_cfg.get("opset", DEFAULT_OPSET))

    feature_names = meta.get("tabular_feature_names")
    prep_path = art / "tabular_prep.joblib"
    if feature_names is None and prep_path.is_file():
        feature_names = TabularPreprocessor.load(prep_path).feature_names

    export_meta = {
        "classes": meta["classes"],
        "image_size": image_size,
        "mean": meta["mean"],
        "std": meta["std"],
        "num_tabular_features": n_tab,
        "tabular_feature_names": feature_names,
        "temperature": temperature,
        "temperature_applied": apply_t,
        "input_names": list(INPUT_NAMES),
        "output_names": list(OUTPUT_NAMES),
    }
    export_onnx(
        model, out_path, image_size, n_tab,
        temperature=graph_t,
        opset=opset,
        dynamic_batch=bool(onnx_cfg.get("dynamic_batch", True)),
        metadata={k: json.dumps(v) for k, v in export_meta.items()},
    )
    parity = verify_parity(
        model, out_path, image_size, n_tab, temperature=graph_t,
        batch_sizes=tuple(onnx_cfg.get("parity_batch_sizes", (1, 3))), atol=atol,
    )
    logger.info("Parity OK (atol=%g): %s", atol, parity["max_abs_diff"])
    result = {**export_meta, "onnx_path": out_path, "opset": opset, "parity": parity}
    write_json(art / METADATA_FILE, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export MultimodalLesionNet to dual-input ONNX.")
    p.add_argument("--artifacts-dir", type=Path, default=None)
    p.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--opset", type=int, default=None)
    p.add_argument("--atol", type=float, default=None)
    t = p.add_mutually_exclusive_group()
    t.add_argument("--apply-temperature", dest="apply_temperature", action="store_true",
                   default=None, help="Bake logits / T into the graph")
    t.add_argument("--no-apply-temperature", dest="apply_temperature", action="store_false")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        result = run_export(
            args.artifacts_dir, config_path=args.config, output=args.output,
            apply_temperature=args.apply_temperature, opset=args.opset, atol=args.atol,
        )
    except ParityError as exc:
        logger.error("%s -- inspect the model or relax with --atol", exc)
        return 1
    print(json.dumps({"onnx_path": str(result["onnx_path"]), "parity": result["parity"]},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
