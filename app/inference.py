"""Framework-free inference for the exported multimodal ONNX model.

Only ``onnxruntime``, NumPy, pandas, Pillow, matplotlib and the fitted
``TabularPreprocessor`` (scikit-learn) are needed: **no PyTorch at serving time**.

Bundle layout (``artifacts/multimodal/``)::

    model.onnx            dual-input graph (image, tabular) -> (logits, embeddings, cam_features)
    onnx_export.json      classes / image_size / mean / std / temperature (optional; the same
                          metadata is also embedded in the ONNX file)
    tabular_prep.joblib   fitted TabularPreprocessor (train split only)
    calibration.json      temperature T for softmax(logits / T)
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

from src.features.tabular_prep import TabularPreprocessor

logger = logging.getLogger(__name__)

DEFAULT_ARTIFACTS_DIR = Path("artifacts/multimodal")
REQUIRED_FILES = ("model.onnx", "tabular_prep.joblib")
CLASS_DESCRIPTIONS: dict[str, str] = {
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
}
SEX_CHOICES = ("male", "female", "unknown")
LOCALIZATION_CHOICES = (
    "abdomen", "acral", "back", "chest", "ear", "face", "foot", "genital", "hand",
    "lower extremity", "neck", "scalp", "trunk", "unknown", "upper extremity",
)


class ArtifactsNotFoundError(FileNotFoundError):
    """Raised when the trained ONNX bundle is missing, with instructions to create it."""


def artifacts_help(artifacts_dir: Path, missing: list[str]) -> str:
    return (
        f"Missing trained artifacts in '{artifacts_dir}': {', '.join(missing)}.\n"
        "Create them with:\n"
        "  python -m src.data.split\n"
        "  python -m src.train --model-type multimodal --device cuda\n"
        "  python -m src.export_onnx\n"
        "(or run notebooks/02_colab_training.ipynb and copy artifacts/multimodal/ here),\n"
        "or point HAM_ARTIFACTS_DIR at an existing bundle."
    )


# --------------------------------------------------------------------------- #
# Pre/post-processing (pure NumPy / Pillow)
# --------------------------------------------------------------------------- #
def preprocess_image(
    image: Image.Image, image_size: int, mean: Any, std: Any
) -> np.ndarray:
    """RGB -> resize (box filter ~ cv2.INTER_AREA used in training) -> ImageNet normalise.

    Returns ``float32`` ``(1, 3, image_size, image_size)``.
    """
    rgb = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BOX)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def compute_cam(features: np.ndarray, method: str = "eigen") -> np.ndarray:
    """Gradient-free class activation map from last-stage features ``(C, H, W)``.

    * ``eigen`` (default): EigenCAM, the projection on the first principal component of
      the spatial feature vectors (Muhammad & Yeasin, 2020). Works with ONNX outputs only.
    * ``mean``: channel-mean of ReLU activations.

    Returns a ``float32`` map ``(H, W)`` scaled to ``[0, 1]``.
    """
    feats = np.asarray(features, dtype=np.float64)
    if feats.ndim == 4:
        feats = feats[0]
    if feats.ndim != 3:
        raise ValueError(f"features must be (C, H, W) or (1, C, H, W), got {feats.shape}")
    c, h, w = feats.shape
    if method == "eigen" and h * w > 1:
        flat = feats.reshape(c, h * w).T  # (HW, C)
        flat = flat - flat.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(flat, full_matrices=False)
        cam = (flat @ vt[0]).reshape(h, w)
        mean_act = np.maximum(feats, 0).mean(axis=0)
        if np.corrcoef(cam.ravel(), mean_act.ravel())[0, 1] < 0:  # resolve SVD sign ambiguity
            cam = -cam
    elif method in ("eigen", "mean"):
        cam = np.maximum(feats, 0).mean(axis=0)
    else:
        raise ValueError(f"Unknown CAM method {method!r}")
    cam = cam - cam.min()
    peak = cam.max()
    return (cam / peak if peak > 0 else np.zeros_like(cam)).astype(np.float32)


def overlay_cam(
    image: Image.Image, cam: np.ndarray, alpha: float = 0.45, colormap: str = "jet",
    max_side: int = 512,
) -> Image.Image:
    """Upsample ``cam`` to the image size and alpha-blend a matplotlib colormap over it."""
    from matplotlib import colormaps  # local import keeps module import light

    base = image.convert("RGB")
    base.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    cam_img = Image.fromarray(np.ascontiguousarray(cam, dtype=np.float32)).resize(
        base.size, Image.Resampling.BICUBIC
    )  # float32 array -> mode "F"
    cam_up = np.clip(np.asarray(cam_img, dtype=np.float32), 0.0, 1.0)
    heat = (colormaps[colormap](cam_up)[..., :3] * 255).astype(np.uint8)
    blended = (1 - alpha) * np.asarray(base, dtype=np.float32) + alpha * heat.astype(np.float32)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def make_demo_image(seed: int = 0, size: tuple[int, int] = (600, 450)) -> Image.Image:
    """Procedural, clearly synthetic dermoscopy-like image (skin + irregular pigmented blob).

    Lets the UI be exercised without the 2.6 GB HAM10000 download. Not a real lesion.
    """
    rng = np.random.default_rng(seed)
    w, h = size
    skin = np.array([224, 172, 150], dtype=np.float32)
    base = np.ones((h, w, 3), dtype=np.float32) * skin
    base += rng.normal(0, 6, size=(h, w, 1))  # skin texture
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))

    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    cx, cy = w / 2 + rng.uniform(-30, 30), h / 2 + rng.uniform(-20, 20)
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    radii = rng.uniform(90, 140) * (1 + 0.18 * np.sin(3 * angles + rng.uniform(0, 6))
                                    + rng.normal(0, 0.05, angles.size))
    draw.polygon([(cx + r * np.cos(a), cy + r * np.sin(a)) for a, r in zip(angles, radii,
                                                                           strict=True)],
                 fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(6))
    lesion = np.asarray(img, dtype=np.float32) * 0.35 + np.array([70, 40, 30], np.float32)
    dots = rng.normal(0, 14, size=(h, w, 1))
    lesion = np.clip(lesion + dots, 0, 255)
    m = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
    out = np.asarray(img, dtype=np.float32) * (1 - m) + lesion * m
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(1.2)
    )


# --------------------------------------------------------------------------- #
# Model bundle
# --------------------------------------------------------------------------- #
@dataclass
class PredictionResult:
    classes: list[str]
    probabilities: np.ndarray      # (C,) calibrated
    logits: np.ndarray             # (C,) raw graph output
    embedding: np.ndarray          # (D,)
    cam: np.ndarray                # (H', W') in [0, 1]
    tabular_features: np.ndarray   # (D_tab,)
    temperature: float
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def pred_index(self) -> int:
        return int(np.argmax(self.probabilities))

    @property
    def pred_dx(self) -> str:
        return self.classes[self.pred_index]

    @property
    def confidence(self) -> float:
        return float(self.probabilities[self.pred_index])

    def label_dict(self) -> dict[str, float]:
        """``{"mel - Melanoma": 0.12, ...}`` for ``gr.Label``."""
        return {
            f"{c} - {CLASS_DESCRIPTIONS.get(c, c)}": float(p)
            for c, p in zip(self.classes, self.probabilities, strict=True)
        }


class ModelBundle:
    """Loads the ONNX model + preprocessing + calibration and runs single-image inference."""

    def __init__(self, artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        missing = [f for f in REQUIRED_FILES if not (self.artifacts_dir / f).is_file()]
        if missing:
            raise ArtifactsNotFoundError(artifacts_help(self.artifacts_dir, missing))

        self.onnx_path = self.artifacts_dir / "model.onnx"
        self.session = ort.InferenceSession(
            self.onnx_path.as_posix(), providers=["CPUExecutionProvider"]
        )
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        if self.input_names != ["image", "tabular"] or len(self.output_names) != 3:
            raise ValueError(
                f"Unexpected ONNX signature {self.input_names} -> {self.output_names}; "
                "re-export with python -m src.export_onnx"
            )

        meta = self._load_metadata()
        self.classes: list[str] = list(meta["classes"])
        self.image_size = int(meta["image_size"])
        self.mean = [float(v) for v in meta["mean"]]
        self.std = [float(v) for v in meta["std"]]
        self.temperature_applied = bool(meta.get("temperature_applied", False))

        cal_path = self.artifacts_dir / "calibration.json"
        t = float(meta.get("temperature", 1.0) or 1.0)
        if cal_path.is_file():
            t = float(json.loads(cal_path.read_text(encoding="utf-8"))["temperature"])
        # If T is already baked into the graph, do not divide twice.
        self.temperature = 1.0 if self.temperature_applied else t
        self.calibration_temperature = t

        self.preprocessor = TabularPreprocessor.load(self.artifacts_dir / "tabular_prep.joblib")
        expected = meta.get("num_tabular_features")
        if expected is not None and int(expected) != self.preprocessor.output_dim:
            raise ValueError(
                f"tabular_prep.joblib outputs {self.preprocessor.output_dim} features but the "
                f"ONNX model expects {expected}; artifacts come from different runs."
            )
        self.model_version = hashlib.sha256(self.onnx_path.read_bytes()).hexdigest()[:12]
        logger.info("Loaded %s (version %s, T=%.3f)", self.onnx_path, self.model_version,
                    self.calibration_temperature)

    def _load_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        for key, value in self.session.get_modelmeta().custom_metadata_map.items():
            try:
                meta[key] = json.loads(value)
            except (TypeError, ValueError):
                meta[key] = value
        export_json = self.artifacts_dir / "onnx_export.json"
        if export_json.is_file():
            meta.update(json.loads(export_json.read_text(encoding="utf-8")))
        missing = [k for k in ("classes", "image_size", "mean", "std") if k not in meta]
        if missing:
            raise ValueError(f"ONNX bundle lacks metadata {missing}; re-run src.export_onnx")
        return meta

    # ------------------------------------------------------------------ #
    def tabular_frame(
        self, age: float | None, sex: str | None, localization: str | None
    ) -> pd.DataFrame:
        age_value = np.nan if age is None or not np.isfinite(float(age)) else float(age)
        return pd.DataFrame(
            {"age": [age_value], "sex": [sex or "unknown"],
             "localization": [localization or "unknown"]}
        )

    def predict(
        self,
        image: Image.Image,
        age: float | None,
        sex: str | None,
        localization: str | None,
        cam_method: str = "eigen",
    ) -> PredictionResult:
        if image is None:
            raise ValueError("Please provide an image.")
        x_img = preprocess_image(image, self.image_size, self.mean, self.std)
        x_tab = self.preprocessor.transform(self.tabular_frame(age, sex, localization))
        logits, emb, cam_feats = self.session.run(
            self.output_names, {"image": x_img, "tabular": x_tab.astype(np.float32)}
        )
        probs = softmax(logits[0], self.temperature)
        return PredictionResult(
            classes=self.classes,
            probabilities=probs,
            logits=np.asarray(logits[0], dtype=np.float32),
            embedding=np.asarray(emb[0], dtype=np.float32),
            cam=compute_cam(cam_feats[0], cam_method),
            tabular_features=x_tab[0],
            temperature=self.calibration_temperature,
        )
