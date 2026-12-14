"""Evaluate trained HAM10000 models on val/test, plot calibration, export drift reference.

Examples::

    python -m src.evaluate --model-type multimodal --device cuda
    python -m src.evaluate --model-type tabular_lgbm

Outputs (``artifacts/<model_type>/``): eval_report.json, confusion_matrix.png,
reliability_diagram.png, predictions.csv. For ``multimodal`` the drift-monitoring
reference population (train+val fused embeddings, probabilities and tabular metadata)
is written to ``<data_dir>/reference_embeddings.parquet``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless (CI / Colab / servers)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.config import load_data_config  # noqa: E402
from src.features.augmentations import build_transforms  # noqa: E402
from src.features.tabular_prep import TabularPreprocessor  # noqa: E402
from src.metrics import classification_metrics, headline, softmax_np  # noqa: E402
from src.models.baselines import TabularLightGBMBaseline  # noqa: E402
from src.models.calibration import TemperatureScaler, compute_ece  # noqa: E402
from src.models.factory import MODEL_TYPES, load_checkpoint  # noqa: E402
from src.pipeline import (  # noqa: E402
    DEFAULT_DATA_CONFIG,
    DEFAULT_TRAIN_CONFIG,
    load_splits,
    load_yaml,
    make_loader,
    predict,
    resolve_device,
    write_json,
)
from src.tracking import Tracker  # noqa: E402
from src.train import (  # noqa: E402
    CALIBRATION_FILE,
    CHECKPOINT_FILE,
    LGBM_FILE,
    PREPROCESSOR_FILE,
)

logger = logging.getLogger(__name__)

REPORT_FILE = "eval_report.json"
CONFUSION_FILE = "confusion_matrix.png"
RELIABILITY_FILE = "reliability_diagram.png"
PREDICTIONS_FILE = "predictions.csv"
REFERENCE_FILE = "reference_embeddings.parquet"


@dataclass
class EvalOptions:
    model_type: str = "multimodal"
    config_path: Path = DEFAULT_TRAIN_CONFIG
    data_config_path: Path = DEFAULT_DATA_CONFIG
    data_dir: Path | None = None
    artifacts_dir: Path | None = None
    image_root: Path | None = None
    device: str | None = None
    batch_size: int | None = None
    num_workers: int | None = None
    splits: tuple[str, ...] | None = None
    reference_output: Path | None = None  # None -> default location
    write_reference: bool = True
    tracking: str | None = "none"


@dataclass
class SplitOutputs:
    df: pd.DataFrame
    probs_raw: np.ndarray
    probs_cal: np.ndarray
    labels: np.ndarray
    embeddings: np.ndarray | None


# --------------------------------------------------------------------------- #
# Inference per model family
# --------------------------------------------------------------------------- #
def _torch_outputs(
    art: Path, splits: dict[str, pd.DataFrame], prep: TabularPreprocessor, opts: EvalOptions,
    feat_defaults: dict[str, Any],
) -> tuple[dict[str, SplitOutputs], dict[str, Any]]:
    device = resolve_device(opts.device or "auto")
    model, ckpt = load_checkpoint(art / CHECKPOINT_FILE, map_location=device)
    meta = ckpt["metadata"]
    scaler = (
        TemperatureScaler.load(art / CALIBRATION_FILE)
        if (art / CALIBRATION_FILE).is_file()
        else TemperatureScaler()
    )
    transform = build_transforms(int(meta["image_size"]), False, mean=meta["mean"], std=meta["std"])
    batch_size = int(opts.batch_size or feat_defaults.get("eval_batch_size", 64))
    num_workers = int(
        opts.num_workers if opts.num_workers is not None else feat_defaults.get("num_workers", 0)
    )
    amp = device.type == "cuda"

    outs: dict[str, SplitOutputs] = {}
    for name, df in splits.items():
        loader = make_loader(
            df, prep.transform(df), transform, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, device=device, return_metadata=True,
        )
        pred = predict(model, loader, device, amp)
        if pred.image_ids != df["image_id"].astype(str).tolist():
            raise AssertionError(f"Prediction order mismatch on split {name!r}")
        outs[name] = SplitOutputs(
            df=df,
            probs_raw=softmax_np(pred.logits),
            probs_cal=np.asarray(scaler.predict_proba(pred.logits)),
            labels=pred.labels,
            embeddings=pred.embeddings,
        )
        logger.info("Predicted %s: %d samples", name, len(df))
    info = {
        "temperature": scaler.temperature,
        "best_epoch": meta.get("best_epoch"),
        "image_size": meta.get("image_size"),
        "device": str(device),
    }
    return outs, info


def _lgbm_outputs(
    art: Path, splits: dict[str, pd.DataFrame], prep: TabularPreprocessor
) -> tuple[dict[str, SplitOutputs], dict[str, Any]]:
    model = TabularLightGBMBaseline.load(art / LGBM_FILE)
    outs = {}
    for name, df in splits.items():
        probs = model.predict_proba(prep.transform(df))
        outs[name] = SplitOutputs(df, probs, probs, df["label"].to_numpy(np.int64), None)
    return outs, {"temperature": None, "calibration": "none (tree model probabilities)"}


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_confusion_matrices(
    reports: dict[str, dict], classes: Sequence[str], path: Path, dpi: int = 120
) -> Path:
    n = len(reports)
    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 5.4), squeeze=False)
    for ax, (split, rep) in zip(axes[0], reports.items(), strict=True):
        cm = np.asarray(rep["metrics"]["confusion_matrix"], dtype=float)
        row = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0)
        im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(classes)), classes, rotation=45)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{split}: macro-F1 {rep['metrics']['macro_f1']:.3f}")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_reliability(
    outs: dict[str, SplitOutputs], n_bins: int, path: Path, dpi: int = 120
) -> Path:
    n = len(outs)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5.0), squeeze=False)
    for ax, (split, o) in zip(axes[0], outs.items(), strict=True):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        for probs, label, color in (
            (o.probs_raw, "uncalibrated", "tab:red"),
            (o.probs_cal, "temperature-scaled", "tab:blue"),
        ):
            res = compute_ece(probs, o.labels, n_bins=n_bins)
            mask = res.bin_counts > 0
            centers = (res.bin_edges[:-1] + res.bin_edges[1:]) / 2
            ax.plot(centers[mask], res.bin_accuracies[mask], "o-", color=color,
                    label=f"{label} (ECE {res.ece:.3f})")
            if probs is o.probs_cal:
                ax.bar(centers, res.bin_counts / max(res.bin_counts.sum(), 1),
                       width=1.0 / n_bins, alpha=0.15, color="gray", label="sample fraction")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence (max probability)")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Reliability diagram: {split}")
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Reference embeddings for drift monitoring
# --------------------------------------------------------------------------- #
def build_reference_frame(
    outs: dict[str, SplitOutputs], splits: Sequence[str], classes: Sequence[str],
    tabular_cols: Sequence[str],
) -> pd.DataFrame:
    frames = []
    for split in splits:
        o = outs[split]
        if o.embeddings is None:
            raise ValueError("Reference embeddings require a torch model")
        df = o.df
        base = pd.DataFrame(
            {
                "image_id": df["image_id"].astype(str).to_numpy(),
                "lesion_id": df["lesion_id"].astype(str).to_numpy()
                if "lesion_id" in df.columns else None,
                "split": split,
                "dx": df["dx"].astype(str).to_numpy(),
                "label": o.labels,
                "pred_label": o.probs_cal.argmax(1),
                "pred_dx": np.asarray(classes)[o.probs_cal.argmax(1)],
                "confidence": o.probs_cal.max(1),
            }
        )
        for col in tabular_cols:
            if col in df.columns:
                base[col] = df[col].to_numpy()
        probs = pd.DataFrame(o.probs_cal, columns=[f"prob_{c}" for c in classes])
        emb = pd.DataFrame(
            o.embeddings, columns=[f"emb_{i:03d}" for i in range(o.embeddings.shape[1])]
        )
        frames.append(pd.concat([base, probs, emb], axis=1))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def run_evaluation(opts: EvalOptions) -> dict[str, Any]:
    t0 = time.time()
    if opts.model_type not in MODEL_TYPES:
        raise ValueError(f"--model-type must be one of {MODEL_TYPES}, got {opts.model_type!r}")
    cfg = load_yaml(opts.config_path)
    data_cfg = load_data_config(opts.data_config_path)
    eval_cfg = dict(cfg.get("evaluation", {}) or {})
    classes = list(data_cfg.classes)
    n_bins = int(cfg.get("calibration", {}).get("n_bins", 15))
    dpi = int(eval_cfg.get("dpi", 120))
    data_dir = Path(opts.data_dir or data_cfg.processed_dir)
    art = Path(opts.artifacts_dir or cfg.get("artifacts_dir", "artifacts")) / opts.model_type
    eval_splits = tuple(opts.splits or eval_cfg.get("splits", ("val", "test")))

    required = [PREPROCESSOR_FILE, LGBM_FILE if opts.model_type == "tabular_lgbm" else CHECKPOINT_FILE]
    missing = [f for f in required if not (art / f).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {art}. Train first: python -m src.train "
            f"--model-type {opts.model_type}"
        )

    write_ref = opts.write_reference and opts.model_type != "tabular_lgbm"
    ref_splits = tuple(eval_cfg.get("reference_splits", ("train", "val"))) if write_ref else ()
    splits = load_splits(data_dir, tuple(dict.fromkeys(eval_splits + ref_splits)),
                         image_root=opts.image_root)
    prep = TabularPreprocessor.load(art / PREPROCESSOR_FILE)

    if opts.model_type == "tabular_lgbm":
        outs, info = _lgbm_outputs(art, splits, prep)
    else:
        outs, info = _torch_outputs(art, splits, prep, opts, cfg.get("data", {}) or {})

    split_reports: dict[str, dict] = {}
    pred_frames = []
    for split in eval_splits:
        o = outs[split]
        m = classification_metrics(o.probs_cal, o.labels, classes, n_bins)
        pre = compute_ece(o.probs_raw, o.labels, n_bins)
        split_reports[split] = {
            "metrics": m,
            "calibration": {
                "ece_pre": pre.ece,
                "ece_post": m["ece"],
                "mce_pre": pre.mce,
                "mce_post": m["mce"],
                "nll_pre": classification_metrics(o.probs_raw, o.labels, classes, n_bins)["nll"],
                "nll_post": m["nll"],
            },
        }
        pred_frames.append(
            pd.DataFrame(
                {
                    "image_id": o.df["image_id"].astype(str).to_numpy(),
                    "split": split,
                    "label": o.labels,
                    "pred_label": o.probs_cal.argmax(1),
                    "confidence": o.probs_cal.max(1),
                    **{f"prob_{c}": o.probs_cal[:, i] for i, c in enumerate(classes)},
                }
            )
        )
        logger.info(
            "%s: macro-F1 %.4f | bal-acc %.4f | PR-AUC %s | ECE %.4f -> %.4f",
            split, m["macro_f1"], m["balanced_accuracy"], m["pr_auc_ovr_macro"], pre.ece, m["ece"],
        )

    art.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrices(split_reports, classes, art / CONFUSION_FILE, dpi)
    plot_reliability({s: outs[s] for s in eval_splits}, n_bins, art / RELIABILITY_FILE, dpi)
    pd.concat(pred_frames, ignore_index=True).to_csv(art / PREDICTIONS_FILE, index=False)

    reference_path = None
    if write_ref:
        reference_path = opts.reference_output or (
            data_dir / eval_cfg.get("reference_embeddings_filename", REFERENCE_FILE)
            if opts.model_type == "multimodal"
            else art / REFERENCE_FILE
        )
        ref = build_reference_frame(outs, ref_splits, classes, data_cfg.tabular_cols)
        Path(reference_path).parent.mkdir(parents=True, exist_ok=True)
        ref.to_parquet(reference_path, index=False)
        logger.info("Wrote %d reference rows -> %s", len(ref), reference_path)

    report = {
        "model_type": opts.model_type,
        "classes": classes,
        "n_bins": n_bins,
        "splits": split_reports,
        "headline": {s: headline(r["metrics"]) for s, r in split_reports.items()},
        "outputs": {
            "confusion_matrix": art / CONFUSION_FILE,
            "reliability_diagram": art / RELIABILITY_FILE,
            "predictions": art / PREDICTIONS_FILE,
            "reference_embeddings": reference_path,
        },
        "duration_s": round(time.time() - t0, 2),
        **info,
    }
    write_json(art / REPORT_FILE, report)

    with Tracker.create(opts.tracking, cfg.get("tracking"), run_name=f"eval-{opts.model_type}",
                        tags={"stage": "evaluate", "model_type": opts.model_type}) as tracker:
        for split, r in split_reports.items():
            tracker.log_metrics(headline(r["metrics"], prefix=f"{split}_"))
        for name in (REPORT_FILE, CONFUSION_FILE, RELIABILITY_FILE):
            tracker.log_artifact(art / name)
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate trained HAM10000 models.")
    p.add_argument("--model-type", choices=MODEL_TYPES, default="multimodal")
    p.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG)
    p.add_argument("--data-config", type=Path, default=DEFAULT_DATA_CONFIG)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--artifacts-dir", type=Path, default=None)
    p.add_argument("--image-root", type=Path, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--splits", nargs="+", default=None, help="default: evaluation.splits")
    p.add_argument("--reference-output", type=Path, default=None)
    p.add_argument("--no-reference", action="store_true", help="Skip reference embeddings")
    p.add_argument("--tracking", choices=("mlflow", "wandb", "none"), default="none")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report = run_evaluation(
        EvalOptions(
            model_type=args.model_type,
            config_path=args.config,
            data_config_path=args.data_config,
            data_dir=args.data_dir,
            artifacts_dir=args.artifacts_dir,
            image_root=args.image_root,
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            splits=tuple(args.splits) if args.splits else None,
            reference_output=args.reference_output,
            write_reference=not args.no_reference,
            tracking=args.tracking,
        )
    )
    print(json.dumps(report["headline"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
