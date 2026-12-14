"""End-to-end training for HAM10000: multimodal fusion, image-only and tabular-only models.

Examples::

    python -m src.train --model-type multimodal   --device cuda
    python -m src.train --model-type image_only   --device cuda --epochs 15
    python -m src.train --model-type tabular_lgbm

Artifacts (``artifacts/<model_type>/``):
    torch models : best_model.pt, tabular_prep.joblib, calibration.json, train_summary.json
    tabular_lgbm : lgbm_baseline.joblib, tabular_prep.joblib, train_summary.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.config import load_data_config
from src.features.augmentations import build_transforms_from_config
from src.features.config import FeatureConfig, load_feature_config
from src.features.dataset import compute_class_weights
from src.features.tabular_prep import TabularPreprocessor
from src.metrics import classification_metrics, headline, softmax_np
from src.models.baselines import TabularLightGBMBaseline
from src.models.calibration import TemperatureScaler
from src.models.factory import (
    MODEL_TYPES,
    build_torch_model,
    model_kwargs_from_config,
    save_checkpoint,
)
from src.models.losses import build_loss
from src.pipeline import (
    DEFAULT_DATA_CONFIG,
    DEFAULT_TRAIN_CONFIG,
    load_splits,
    load_yaml,
    make_loader,
    predict,
    resolve_device,
    set_seed,
    write_json,
)
from src.tracking import Tracker

logger = logging.getLogger(__name__)

PREPROCESSOR_FILE = "tabular_prep.joblib"
CHECKPOINT_FILE = "best_model.pt"
CALIBRATION_FILE = "calibration.json"
LGBM_FILE = "lgbm_baseline.joblib"
SUMMARY_FILE = "train_summary.json"


@dataclass
class TrainOptions:
    """Programmatic equivalent of the CLI (``None`` = use config value)."""

    model_type: str = "multimodal"
    config_path: Path = DEFAULT_TRAIN_CONFIG
    data_config_path: Path = DEFAULT_DATA_CONFIG
    data_dir: Path | None = None
    artifacts_dir: Path | None = None
    image_root: Path | None = None
    epochs: int | None = None
    device: str | None = None
    batch_size: int | None = None
    num_workers: int | None = None
    image_size: int | None = None
    pretrained: bool | None = None
    tracking: str | None = None
    seed: int | None = None
    max_train_batches: int | None = None  # debugging / smoke tests
    extra: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def build_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int, min_lr: float
) -> torch.optim.lr_scheduler.LRScheduler:
    """Per-epoch schedule: optional linear warmup, then ``CosineAnnealingLR``."""
    warmup = max(0, min(warmup_epochs, epochs - 1))
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs - warmup), eta_min=min_lr
    )
    if warmup == 0:
        return cosine
    linear = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[linear, cosine], milestones=[warmup]
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    amp: bool,
    grad_clip_norm: float | None,
    max_batches: int | None = None,
) -> float:
    model.train()
    total, n = 0.0, 0
    for i, (images, tabular, labels) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        tabular = tabular.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(images, tabular)
        loss = criterion(logits.float(), labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at batch {i}: {loss.item()}")
        scaler.scale(loss).backward()
        if grad_clip_norm:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.detach()) * len(labels)
        n += len(labels)
    return total / max(n, 1)


def _resolve(opts: TrainOptions) -> tuple[dict, Any, FeatureConfig, Path, Path]:
    if opts.model_type not in MODEL_TYPES:
        raise ValueError(f"--model-type must be one of {MODEL_TYPES}, got {opts.model_type!r}")
    cfg = load_yaml(opts.config_path)
    data_cfg = load_data_config(opts.data_config_path)
    feat_cfg = load_feature_config(opts.config_path, data_config=data_cfg)  # alignment check
    overrides = {
        k: v
        for k, v in {
            "image_size": opts.image_size,
            "batch_size": opts.batch_size,
            "eval_batch_size": opts.batch_size,
            "num_workers": opts.num_workers,
        }.items()
        if v is not None
    }
    feat_cfg = replace(feat_cfg, **overrides)
    if int(cfg.get("model", {}).get("num_classes", 7)) != len(data_cfg.classes):
        raise ValueError("model.num_classes must equal len(data_config.classes)")
    data_dir = Path(opts.data_dir or data_cfg.processed_dir)
    artifacts_dir = Path(opts.artifacts_dir or cfg.get("artifacts_dir", "artifacts"))
    return cfg, data_cfg, feat_cfg, data_dir, artifacts_dir / opts.model_type


# --------------------------------------------------------------------------- #
# Training entry points
# --------------------------------------------------------------------------- #
def run_training(opts: TrainOptions) -> dict[str, Any]:
    """Train ``opts.model_type``; returns the summary also written to train_summary.json."""
    t0 = time.time()
    cfg, data_cfg, feat_cfg, data_dir, out_dir = _resolve(opts)
    seed = int(opts.seed if opts.seed is not None else cfg.get("seed", 42))
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = list(data_cfg.classes)

    splits = load_splits(data_dir, ("train", "val"), image_root=opts.image_root)
    train_df, val_df = splits["train"], splits["val"]
    logger.info("Loaded %d train / %d val rows from %s", len(train_df), len(val_df), data_dir)

    # Tabular preprocessing: fit on TRAIN only.
    prep = TabularPreprocessor.from_config(feat_cfg).fit(train_df)
    x_train, x_val = prep.transform(train_df), prep.transform(val_df)
    y_train = train_df["label"].to_numpy(np.int64)
    y_val = val_df["label"].to_numpy(np.int64)
    prep.save(out_dir / PREPROCESSOR_FILE)

    tracking_cfg = dict(cfg.get("tracking", {}) or {})
    run_params = {
        "model_type": opts.model_type,
        "seed": seed,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "tabular_dim": prep.output_dim,
        "data": asdict(feat_cfg),
        "config": cfg,
    }
    with Tracker.create(
        opts.tracking, tracking_cfg, run_name=f"train-{opts.model_type}",
        tags={"stage": "train", "model_type": opts.model_type},
    ) as tracker:
        tracker.log_params(run_params)
        if opts.model_type == "tabular_lgbm":
            summary = _train_lgbm(cfg, classes, x_train, y_train, x_val, y_val, out_dir)
        else:
            summary = _train_torch(
                opts, cfg, feat_cfg, classes, seed, train_df, val_df,
                x_train, x_val, y_train, prep, out_dir, tracker,
            )
        summary.update(
            {
                "model_type": opts.model_type,
                "seed": seed,
                "data_dir": data_dir,
                "artifacts_dir": out_dir,
                "n_train": len(train_df),
                "n_val": len(val_df),
                "classes": classes,
                "tabular_feature_names": prep.feature_names,
                "tracking_backend": tracker.backend,
                "duration_s": round(time.time() - t0, 2),
            }
        )
        summary_path = write_json(out_dir / SUMMARY_FILE, summary)
        tracker.log_metrics(headline(summary["val_metrics"], prefix="final_val_"))
        for name in (SUMMARY_FILE, CALIBRATION_FILE, PREPROCESSOR_FILE):
            tracker.log_artifact(out_dir / name)
        if tracking_cfg.get("log_model_checkpoint"):
            tracker.log_artifact(out_dir / CHECKPOINT_FILE)
    logger.info("Training finished in %.1fs -> %s", time.time() - t0, summary_path)
    return summary


def _train_lgbm(
    cfg: dict, classes: list[str], x_train, y_train, x_val, y_val, out_dir: Path
) -> dict[str, Any]:
    model = TabularLightGBMBaseline.from_config(cfg, num_classes=len(classes))
    model.fit(x_train, y_train, x_val, y_val)
    model.save(out_dir / LGBM_FILE)
    n_bins = int(cfg.get("calibration", {}).get("n_bins", 15))
    val_metrics = classification_metrics(model.predict_proba(x_val), y_val, classes, n_bins)
    best_iter = getattr(model.model_, "best_iteration_", None)
    logger.info("LightGBM val macro-F1 %.4f", val_metrics["macro_f1"])
    return {
        "val_metrics": val_metrics,
        "best_iteration": int(best_iter) if best_iter else None,
        "artifacts": {"model": LGBM_FILE, "preprocessor": PREPROCESSOR_FILE},
    }


def _train_torch(
    opts: TrainOptions,
    cfg: dict,
    feat_cfg: FeatureConfig,
    classes: list[str],
    seed: int,
    train_df,
    val_df,
    x_train: np.ndarray,
    x_val: np.ndarray,
    y_train: np.ndarray,
    prep: TabularPreprocessor,
    out_dir: Path,
    tracker: Tracker,
) -> dict[str, Any]:
    tr_cfg = dict(cfg.get("training", {}) or {})
    opt_cfg = dict(cfg.get("optimizer", {}) or {})
    sched_cfg = dict(cfg.get("scheduler", {}) or {})
    loss_cfg = dict(cfg.get("loss", {}) or {})
    cal_cfg = dict(cfg.get("calibration", {}) or {})
    es_cfg = dict(tr_cfg.get("early_stopping", {}) or {})

    device = resolve_device(opts.device or cfg.get("device", "auto"))
    epochs = int(opts.epochs or tr_cfg.get("epochs", 20))
    amp = bool(tr_cfg.get("mixed_precision", True)) and device.type == "cuda"
    n_bins = int(cal_cfg.get("n_bins", 15))
    logger.info("Device %s | epochs %d | AMP %s", device, epochs, amp)

    # Data
    class_weights = compute_class_weights(
        y_train, len(classes), strategy=loss_cfg.get("class_weight_strategy", "inverse_freq")
    )
    train_loader = make_loader(
        train_df, x_train, build_transforms_from_config(feat_cfg, True, seed=seed),
        batch_size=feat_cfg.batch_size, shuffle=True, num_workers=feat_cfg.num_workers,
        device=device, seed=seed,
    )
    val_loader = make_loader(
        val_df, x_val, build_transforms_from_config(feat_cfg, False),
        batch_size=feat_cfg.eval_batch_size, shuffle=False, num_workers=feat_cfg.num_workers,
        device=device, seed=seed, return_metadata=True,
    )

    # Model / loss / optimiser
    model_kwargs = model_kwargs_from_config(
        opts.model_type, cfg, prep.output_dim, pretrained=opts.pretrained
    )
    model = build_torch_model(opts.model_type, model_kwargs).to(device)
    criterion = build_loss(loss_cfg, class_weights).to(device)
    lr_cfg = dict(opt_cfg.get("lr", {}) or {})
    groups = model.get_param_groups(
        backbone_lr=float(lr_cfg.get("backbone", 1e-4)),
        head_lr=float(lr_cfg.get("head", 1e-3)),
        weight_decay=float(opt_cfg.get("weight_decay", 0.05)),
    )
    optimizer = torch.optim.AdamW(groups)
    scheduler = build_scheduler(
        optimizer, epochs, int(sched_cfg.get("warmup_epochs", 0)),
        float(sched_cfg.get("min_lr", 0.0)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    freeze_epochs = int(cfg.get("model", {}).get("freeze_backbone_epochs", 0))
    patience = int(es_cfg.get("patience", 5))
    min_delta = float(es_cfg.get("min_delta", 0.0))
    clip = tr_cfg.get("grad_clip_norm")

    best_f1, best_epoch, bad_epochs = -math.inf, 0, 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        frozen = epoch <= freeze_epochs
        model.freeze_backbone(frozen)
        te = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, amp,
            float(clip) if clip else None, opts.max_train_batches,
        )
        val_pred = predict(model, val_loader, device, amp)
        val_m = classification_metrics(softmax_np(val_pred.logits), val_pred.labels, classes,
                                       n_bins)
        with torch.no_grad():
            val_loss = float(
                criterion(torch.from_numpy(val_pred.logits).to(device),
                          torch.from_numpy(val_pred.labels).to(device))
            )
        lrs = {g["name"]: g["lr"] for g in optimizer.param_groups}
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **headline(val_m, prefix="val_"),
            "lr_backbone": lrs.get("backbone", 0.0),
            "lr_head": lrs.get("head", 0.0),
            "backbone_frozen": frozen,
            "epoch_time_s": round(time.time() - te, 2),
        }
        history.append(row)
        tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
        logger.info(
            "epoch %d/%d train_loss %.4f val_loss %.4f val_macro_f1 %.4f val_bal_acc %.4f",
            epoch, epochs, train_loss, val_loss, val_m["macro_f1"], val_m["balanced_accuracy"],
        )

        if val_m["macro_f1"] > best_f1 + min_delta:
            best_f1, best_epoch, bad_epochs = val_m["macro_f1"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
        scheduler.step()
        if bad_epochs >= patience:
            logger.info("Early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
            break

    # Restore best epoch, then calibrate on validation logits.
    assert best_state is not None
    model.load_state_dict(best_state)
    model.freeze_backbone(False)
    val_pred = predict(model, val_loader, device, amp)
    temp = TemperatureScaler().fit(
        val_pred.logits, val_pred.labels,
        max_iter=int(cal_cfg.get("max_iter", 100)), lr=float(cal_cfg.get("lr", 0.01)),
    ) if cal_cfg.get("enabled", True) else TemperatureScaler()
    temp.save(out_dir / CALIBRATION_FILE)

    raw = classification_metrics(softmax_np(val_pred.logits), val_pred.labels, classes, n_bins)
    cal = classification_metrics(temp.predict_proba(val_pred.logits), val_pred.labels, classes,
                                 n_bins)
    logger.info(
        "Best epoch %d | val macro-F1 %.4f | T=%.3f | ECE %.4f -> %.4f",
        best_epoch, best_f1, temp.temperature, raw["ece"], cal["ece"],
    )

    metadata = {
        "classes": classes,
        "image_size": feat_cfg.image_size,
        "mean": list(feat_cfg.mean),
        "std": list(feat_cfg.std),
        "num_tabular_features": prep.output_dim,
        "tabular_feature_names": prep.feature_names,
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_f1),
        "temperature": temp.temperature,
        "seed": seed,
        "train_config": cfg,
    }
    save_checkpoint(out_dir / CHECKPOINT_FILE, model, opts.model_type, model_kwargs, metadata)

    return {
        "device": str(device),
        "epochs_requested": epochs,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_f1),
        "history": history,
        "class_weights": class_weights.tolist(),
        "temperature": temp.temperature,
        "val_metrics_uncalibrated": headline(raw),
        "val_metrics": cal,
        "model_kwargs": model_kwargs,
        "image_size": feat_cfg.image_size,
        "artifacts": {
            "checkpoint": CHECKPOINT_FILE,
            "preprocessor": PREPROCESSOR_FILE,
            "calibration": CALIBRATION_FILE,
        },
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train HAM10000 models.")
    p.add_argument("--model-type", choices=MODEL_TYPES, default="multimodal")
    p.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG)
    p.add_argument("--data-config", type=Path, default=DEFAULT_DATA_CONFIG)
    p.add_argument("--data-dir", type=Path, default=None,
                   help="Directory with train/val/test.csv (default: data_config processed_dir)")
    p.add_argument("--artifacts-dir", type=Path, default=None,
                   help="Root artifacts dir (default: train_config artifacts_dir)")
    p.add_argument("--image-root", type=Path, default=None,
                   help="Prefix for relative image_path values (default: cwd)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:N")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--no-pretrained", action="store_true", help="Random-init backbone (offline)")
    p.add_argument("--tracking", choices=("mlflow", "wandb", "none"), default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--max-train-batches", type=int, default=None, help="Debug: cap batches/epoch")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    opts = TrainOptions(
        model_type=args.model_type,
        config_path=args.config,
        data_config_path=args.data_config,
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        image_root=args.image_root,
        epochs=args.epochs,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        pretrained=False if args.no_pretrained else None,
        tracking=args.tracking,
        seed=args.seed,
        max_train_batches=args.max_train_batches,
    )
    summary = run_training(opts)
    print(json.dumps(headline(summary["val_metrics"], prefix="val_"), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
