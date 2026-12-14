"""Evidently drift report: reference (train+val) vs. current (production or simulated shift).

Covers three groups:
    tabular      age, sex, localization
    predictions  pred_dx, confidence, prob_<class>
    embeddings   fused ``emb_*`` vectors: Evidently ``EmbeddingsDrift`` with a domain-classifier
                 (ROC-AUC) method and a per-component ratio method, plus per-component drift
                 of the top PCA components (fitted on the reference) for readable plots.

Inputs (defaults):
    reference  data/processed/reference_embeddings.parquet (written by src.evaluate)
    current    artifacts/<model>/production_logs.parquet (written by app/) or
               data/drift_samples/drift_batch.parquet (``--generate-sample``)

Outputs: monitoring/reports/drift_report.html + drift_summary.json

Examples::

    python -m monitoring.generate_drift_report                       # production logs
    python -m monitoring.generate_drift_report --generate-sample     # simulated domain shift
    python -m monitoring.generate_drift_report --synthetic-if-missing   # CI without data/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

with warnings.catch_warnings():
    # evidently.legacy imports numpy.core (deprecated alias) at import time.
    warnings.simplefilter("ignore", DeprecationWarning)
    import evidently
    from evidently import DataDefinition, Dataset, Report
    from evidently.legacy.metrics.data_drift.embedding_drift_methods import model, ratio
    from evidently.metrics import DriftedColumnsCount, EmbeddingsDrift
    from evidently.presets import DataDriftPreset

logger = logging.getLogger(__name__)

CLASSES: tuple[str, ...] = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
TABULAR_COLUMNS: tuple[str, ...] = ("age", "sex", "localization")
SUBSETS = ("all", "tabular", "predictions", "embeddings")
MODEL_TYPES = ("multimodal", "image_only")
DEFAULT_REPORT_DIR = Path("monitoring/reports")
DEFAULT_DRIFT_DIR = Path("data/drift_samples")
EMBEDDING_NAME = "fused"
PCA_COMPONENTS = 8
SHIFT_TYPES = ("brightness", "blur", "noise", "combined")

# Approximate HAM10000 marginals (used only for synthetic CI data).
_DX_P = {"akiec": 0.033, "bcc": 0.051, "bkl": 0.110, "df": 0.011, "mel": 0.111, "nv": 0.670,
         "vasc": 0.014}
_LOC_P = {"back": 0.22, "lower extremity": 0.21, "trunk": 0.14, "upper extremity": 0.11,
          "abdomen": 0.10, "face": 0.07, "chest": 0.04, "foot": 0.03, "unknown": 0.02,
          "neck": 0.02, "scalp": 0.013, "hand": 0.009, "ear": 0.006, "genital": 0.005,
          "acral": 0.002}
_SITE_SHIFT = ("acral", "scalp", "face", "hand")


@dataclass
class DriftInputs:
    reference: pd.DataFrame
    current: pd.DataFrame
    mode: str                  # production | drift_sample | synthetic
    reference_path: str | None
    current_path: str | None
    sample_method: str | None = None


# --------------------------------------------------------------------------- #
# Synthetic data (CI without data/ and artifacts/)
# --------------------------------------------------------------------------- #
def _normalize(p: dict[str, float]) -> tuple[list[str], np.ndarray]:
    keys = list(p)
    w = np.asarray([p[k] for k in keys], dtype=float)
    return keys, w / w.sum()


def make_synthetic_reference(n: int = 800, emb_dim: int = 32, seed: int = 0) -> pd.DataFrame:
    """HAM10000-like reference population with class-conditional Gaussian embeddings."""
    rng = np.random.default_rng(seed)
    dx_keys, dx_w = _normalize(_DX_P)
    loc_keys, loc_w = _normalize(_LOC_P)
    labels = rng.choice(len(CLASSES), size=n, p=[dx_w[dx_keys.index(c)] for c in CLASSES])
    centers = rng.normal(0, 1.0, size=(len(CLASSES), emb_dim))
    emb = centers[labels] + rng.normal(0, 0.8, size=(n, emb_dim))
    scores = emb @ centers.T / np.sqrt(emb_dim)
    probs = np.exp(scores - scores.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    age = np.clip(rng.normal(52, 17, n), 0, 85).round()
    age[rng.random(n) < 0.02] = np.nan
    df = pd.DataFrame(
        {
            "image_id": [f"SYN_{i:06d}" for i in range(n)],
            "split": "train",
            "dx": np.asarray(CLASSES)[labels],
            "label": labels,
            "age": age,
            "sex": rng.choice(["male", "female", "unknown"], n, p=[0.54, 0.45, 0.01]),
            "localization": rng.choice(loc_keys, n, p=loc_w),
        }
    )
    return _attach_predictions(df, probs, emb)


def _attach_predictions(df: pd.DataFrame, probs: np.ndarray, emb: np.ndarray) -> pd.DataFrame:
    out = df.reset_index(drop=True).copy()
    out["pred_label"] = probs.argmax(1)
    out["pred_dx"] = np.asarray(CLASSES)[probs.argmax(1)]
    out["confidence"] = probs.max(1)
    prob_df = pd.DataFrame(probs, columns=[f"prob_{c}" for c in CLASSES])
    emb_df = pd.DataFrame(emb.astype(np.float32),
                          columns=[f"emb_{i:03d}" for i in range(emb.shape[1])])
    return pd.concat([out, prob_df, emb_df], axis=1)


def shift_metadata(df: pd.DataFrame, rng: np.random.Generator, age_shift: float = 15.0,
                   site_shift_frac: float = 0.5) -> pd.DataFrame:
    """Older patients + a different anatomical-site mix (e.g. a new clinic)."""
    out = df.copy()
    out["age"] = np.clip(pd.to_numeric(out["age"], errors="coerce") + age_shift, 0, 100)
    move = rng.random(len(out)) < site_shift_frac
    out.loc[move, "localization"] = rng.choice(_SITE_SHIFT, int(move.sum()))
    return out


def simulate_embedding_shift(reference: pd.DataFrame, n: int = 300, seed: int = 1,
                             magnitude: float = 0.75) -> pd.DataFrame:
    """Domain shift without images/ONNX: shifted + noisier embeddings, flatter probabilities,
    older patients and a different site mix."""
    rng = np.random.default_rng(seed)
    emb_cols = [c for c in reference.columns if c.startswith("emb_")]
    prob_cols = [f"prob_{c}" for c in CLASSES if f"prob_{c}" in reference.columns]
    base = reference.sample(n=n, replace=len(reference) < n, random_state=seed)
    emb = base[emb_cols].to_numpy(np.float64)
    std = emb.std(0, keepdims=True) + 1e-6
    direction = rng.normal(size=(1, emb.shape[1]))
    direction /= np.linalg.norm(direction)
    emb = emb + magnitude * std * direction * np.sqrt(emb.shape[1]) * 0.5
    emb = emb + rng.normal(0, 0.5, size=emb.shape) * std
    probs = base[prob_cols].to_numpy(np.float64)
    probs = 0.6 * probs + 0.4 / probs.shape[1]          # less confident under shift
    meta = shift_metadata(base.drop(columns=emb_cols + prob_cols), rng)
    meta = meta.drop(columns=[c for c in ("pred_label", "pred_dx", "confidence") if c in meta])
    out = _attach_predictions(meta, probs, emb)
    out["source"] = "simulated:embedding_shift"
    return out


# --------------------------------------------------------------------------- #
# Image-level domain shift through the ONNX model
# --------------------------------------------------------------------------- #
def perturb_image(image: Image.Image, kind: str, rng: np.random.Generator) -> Image.Image:
    """Simulated acquisition shift: lighting, defocus blur, sensor noise, or all three."""
    if kind not in SHIFT_TYPES:
        raise ValueError(f"Unknown shift {kind!r}; choose from {SHIFT_TYPES}")
    img = image.convert("RGB")
    if kind in ("brightness", "combined"):
        img = ImageEnhance.Brightness(img).enhance(float(rng.uniform(1.35, 1.6)))
        arr = np.asarray(img, dtype=np.float32) * np.array([1.08, 1.0, 0.88])  # warm cast
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if kind in ("blur", "combined"):
        img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(2.0, 3.5))))
    if kind in ("noise", "combined"):
        arr = np.asarray(img, dtype=np.float32) + rng.normal(0, 18, size=(img.height, img.width, 3))
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img


def generate_drift_sample(
    reference: pd.DataFrame,
    *,
    n: int = 200,
    seed: int = 0,
    artifacts_dir: Path = Path("artifacts/multimodal"),
    split_csv: Path = Path("data/processed/test.csv"),
    out_dir: Path = DEFAULT_DRIFT_DIR,
    save_images: bool = True,
) -> tuple[pd.DataFrame, str]:
    """Create a domain-shifted batch.

    Uses real held-out images + the ONNX model when both are available (method ``onnx``);
    otherwise shifts reference embeddings synthetically (method ``synthetic_embeddings``).
    """
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = None
    if split_csv.is_file() and (artifacts_dir / "model.onnx").is_file():
        try:
            from app.inference import ModelBundle

            bundle = ModelBundle(artifacts_dir)
        except Exception as exc:  # fall back to synthetic embeddings
            logger.warning("ONNX bundle unavailable (%s); using synthetic embeddings", exc)

    if bundle is None:
        logger.info("Generating synthetic embedding-shift sample (n=%d)", n)
        return simulate_embedding_shift(reference, n=n, seed=seed), "synthetic_embeddings"

    from app.logging_utils import PredictionLogger

    split = pd.read_csv(split_csv)
    split = split[split["image_path"].map(lambda p: Path(p).is_file())]
    if split.empty:
        logger.warning("No readable images in %s; using synthetic embeddings", split_csv)
        return simulate_embedding_shift(reference, n=n, seed=seed), "synthetic_embeddings"
    rows_in = split.sample(n=min(n, len(split)), random_state=seed).reset_index(drop=True)
    rows_in = shift_metadata(rows_in, rng)
    img_dir = out_dir / "images"
    if save_images:
        img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in rows_in.iterrows():
        kind = SHIFT_TYPES[i % len(SHIFT_TYPES)]
        with Image.open(r["image_path"]) as im:
            shifted = perturb_image(im, kind, rng)
        if save_images:
            shifted.save(img_dir / f"{r['image_id']}_{kind}.jpg", quality=92)
        age = None if pd.isna(r["age"]) else float(r["age"])
        result = bundle.predict(shifted, age, str(r["sex"]), str(r["localization"]))
        row = PredictionLogger.build_row(
            result, age=age, sex=str(r["sex"]), localization=str(r["localization"]),
            image=shifted, source=f"simulated:{kind}", model_version=bundle.model_version,
        )
        row.update(image_id=r["image_id"], dx=r.get("dx"), shift=kind)
        rows.append(row)
    logger.info("Generated %d shifted samples through ONNX (%s)", len(rows), ", ".join(SHIFT_TYPES))
    return pd.DataFrame(rows), "onnx"


# --------------------------------------------------------------------------- #
# Input resolution
# --------------------------------------------------------------------------- #
def default_reference_path(model_type: str) -> Path:
    if model_type == "image_only":
        return Path("artifacts/image_only/reference_embeddings.parquet")
    return Path("data/processed/reference_embeddings.parquet")


def resolve_inputs(args: argparse.Namespace) -> DriftInputs:
    ref_path = Path(args.reference or default_reference_path(args.model_type))
    drift_dir = Path(args.drift_dir)
    synthetic = False
    if ref_path.is_file():
        reference = pd.read_parquet(ref_path)
    elif args.synthetic_if_missing:
        logger.warning("Reference %s not found; using a synthetic reference population", ref_path)
        reference = make_synthetic_reference(seed=args.seed)
        drift_dir.mkdir(parents=True, exist_ok=True)
        ref_path = drift_dir / "synthetic_reference.parquet"
        reference.to_parquet(ref_path, index=False)
        synthetic = True
    else:
        raise FileNotFoundError(
            f"Reference embeddings not found at {ref_path}. Create them with "
            "`python -m src.evaluate --model-type multimodal`, or pass --synthetic-if-missing."
        )

    sample_method = None
    if args.generate_sample:
        current, sample_method = generate_drift_sample(
            reference, n=args.n_samples, seed=args.seed,
            artifacts_dir=Path("artifacts") / args.model_type,
            split_csv=Path(args.split_csv), out_dir=drift_dir,
        )
        cur_path = drift_dir / "drift_batch.parquet"
        current.to_parquet(cur_path, index=False)
        mode = "synthetic" if synthetic else "drift_sample"
    else:
        cur_path = Path(args.current) if args.current else None
        candidates = [cur_path] if cur_path else [
            Path("artifacts") / args.model_type / "production_logs.parquet",
            drift_dir / "drift_batch.parquet",
        ]
        found = next((p for p in candidates if p is not None and p.is_file()), None)
        if found is not None and not synthetic:
            current, cur_path = pd.read_parquet(found), found
            mode = "production" if "production_logs" in found.name else "drift_sample"
        elif args.synthetic_if_missing:
            logger.warning("No current data found; simulating a shifted batch from the reference")
            current = simulate_embedding_shift(reference, n=args.n_samples, seed=args.seed + 1)
            drift_dir.mkdir(parents=True, exist_ok=True)
            cur_path = drift_dir / "synthetic_current.parquet"
            current.to_parquet(cur_path, index=False)
            mode, sample_method = "synthetic", "synthetic_embeddings"
        else:
            raise FileNotFoundError(
                f"No current data found (looked for {[str(c) for c in candidates]}). Serve "
                "predictions with `python -m app.app`, use --generate-sample, or "
                "--synthetic-if-missing."
            )
    return DriftInputs(reference, current, mode, str(ref_path),
                       str(cur_path) if cur_path else None, sample_method)


# --------------------------------------------------------------------------- #
# Evidently report
# --------------------------------------------------------------------------- #
def _column_groups(ref: pd.DataFrame, cur: pd.DataFrame, subset: str) -> dict[str, list[str]]:
    common = set(ref.columns) & set(cur.columns)
    tab = [c for c in TABULAR_COLUMNS if c in common]
    pred = [c for c in ("pred_dx", "confidence") if c in common]
    pred += [f"prob_{c}" for c in CLASSES if f"prob_{c}" in common]
    emb = sorted(c for c in common if c.startswith("emb_"))
    groups = {
        "tabular": tab if subset in ("all", "tabular") else [],
        "predictions": pred if subset in ("all", "predictions") else [],
        "embeddings": emb if subset in ("all", "embeddings") else [],
    }
    if not any(groups.values()):
        raise ValueError(f"No shared columns to compare for subset {subset!r}")
    return groups


def _pca_components(ref: pd.DataFrame, cur: pd.DataFrame, emb: list[str], k: int
                    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[float]]:
    """Project embeddings on the top-k principal components of the reference."""
    r = ref[emb].to_numpy(np.float64)
    c = cur[emb].to_numpy(np.float64)
    mu = r.mean(0, keepdims=True)
    _, s, vt = np.linalg.svd(r - mu, full_matrices=False)
    k = min(k, vt.shape[0])
    names = [f"emb_pc_{i + 1:02d}" for i in range(k)]
    explained = (s[:k] ** 2 / max((s**2).sum(), 1e-12)).tolist()
    return (pd.DataFrame((r - mu) @ vt[:k].T, columns=names, index=ref.index),
            pd.DataFrame((c - mu) @ vt[:k].T, columns=names, index=cur.index), names, explained)


def _prepare(df: pd.DataFrame, numerical: list[str], categorical: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in numerical:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    for col in categorical:
        out[col] = out[col].astype("string").fillna("unknown").astype(str)
    return out


def build_report(inputs: DriftInputs, subset: str = "all", pca_components: int = PCA_COMPONENTS
                 ) -> tuple[Any, dict[str, Any]]:
    groups = _column_groups(inputs.reference, inputs.current, subset)
    ref, cur = inputs.reference.copy(), inputs.current.copy()
    emb = groups["embeddings"]
    pc_names: list[str] = []
    explained: list[float] = []
    if emb:
        ref_pc, cur_pc, pc_names, explained = _pca_components(ref, cur, emb, pca_components)
        ref, cur = pd.concat([ref, ref_pc], axis=1), pd.concat([cur, cur_pc], axis=1)

    feature_cols = groups["tabular"] + groups["predictions"]
    categorical = [c for c in feature_cols if c in ("sex", "localization", "pred_dx")]
    numerical = [c for c in feature_cols if c not in categorical] + emb + pc_names
    keep = list(dict.fromkeys(categorical + numerical))
    ref, cur = _prepare(ref[keep], numerical, categorical), _prepare(cur[keep], numerical,
                                                                     categorical)
    definition = DataDefinition(
        numerical_columns=numerical,
        categorical_columns=categorical,
        embeddings={EMBEDDING_NAME: emb} if emb else None,
    )

    metrics: list[Any] = []
    if feature_cols:
        metrics.append(DataDriftPreset(columns=feature_cols))
    if emb:
        metrics += [
            EmbeddingsDrift(embeddings_name=EMBEDDING_NAME, drift_method=model()),
            EmbeddingsDrift(embeddings_name=EMBEDDING_NAME, drift_method=ratio()),
            DriftedColumnsCount(columns=pc_names),
        ]
    report = Report(metrics, metadata={"mode": inputs.mode, "subset": subset})
    with warnings.catch_warnings():
        # scipy's chi-square divides by zero when a category is absent from the reference
        warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"scipy\.stats")
        snapshot = report.run(
            Dataset.from_pandas(cur, data_definition=definition),
            Dataset.from_pandas(ref, data_definition=definition),
        )
    context = {"groups": groups, "pca_components": pc_names, "pca_explained": explained}
    return snapshot, context


def _detected(method: str, value: float, threshold: float) -> bool:
    """Evidently reports p-values for statistical tests and distances otherwise."""
    return value < threshold if "p_value" in method else value >= threshold


def summarize(snapshot: Any, inputs: DriftInputs, context: dict[str, Any], subset: str
              ) -> dict[str, Any]:
    groups = context["groups"]
    column_group = {c: g for g, cols in groups.items() for c in cols}
    columns: dict[str, dict[str, Any]] = {}
    embeddings: dict[str, Any] = {"n_dims": len(groups["embeddings"]),
                                  "pca_explained_variance": context["pca_explained"]}
    feature_share = None
    for m in snapshot.dict()["metrics"]:
        cfg, value = m["config"], m["value"]
        kind = cfg.get("type", "").rsplit(":", 1)[-1]
        if kind == "ValueDrift" and cfg["column"] in column_group:
            method, thr = cfg.get("method") or "", float(cfg.get("threshold") or 0.05)
            columns[cfg["column"]] = {
                "group": column_group[cfg["column"]],
                "method": method,
                "threshold": thr,
                "score": float(value),
                "drift_detected": _detected(method, float(value), thr),
            }
        elif kind == "DriftedColumnsCount":
            cols = cfg.get("columns") or []
            entry = {"drifted_count": int(value["count"]), "share": float(value["share"]),
                     "drift_share_threshold": float(cfg.get("drift_share", 0.5))}
            if cols and all(c.startswith("emb_pc_") for c in cols):
                embeddings["pca_components"] = {**entry, "columns": cols}
            else:
                feature_share = entry
        elif kind == "EmbeddingsDrift":
            dm = cfg.get("drift_method") or {}
            name = dm.get("type", "").rsplit(":", 1)[-1]
            thr = float(dm.get("threshold", 0.55 if "Model" in name else 0.2))
            key = "domain_classifier" if "Model" in name else "component_ratio"
            embeddings[key] = {
                "method": name,
                "score": float(value),
                "threshold": thr,
                "drift_detected": float(value) > thr,
                "score_meaning": "ROC-AUC of reference-vs-current classifier"
                if key == "domain_classifier" else "share of drifted embedding components",
            }

    def group_summary(group: str) -> dict[str, Any]:
        cols = {c: v for c, v in columns.items() if v["group"] == group}
        drifted = sorted(c for c, v in cols.items() if v["drift_detected"])
        return {"n_columns": len(cols), "drifted_columns": drifted,
                "share_drifted": len(drifted) / len(cols) if cols else 0.0}

    tab, pred = group_summary("tabular"), group_summary("predictions")
    emb_flag = bool(embeddings.get("domain_classifier", {}).get("drift_detected", False))
    dataset_drift = bool(feature_share and feature_share["share"] >= feature_share[
        "drift_share_threshold"])
    alerts = []
    if tab["drifted_columns"]:
        alerts.append(f"tabular drift in {tab['drifted_columns']}")
    if pred["drifted_columns"]:
        alerts.append(f"prediction drift in {pred['drifted_columns']}")
    if emb_flag:
        auc = embeddings["domain_classifier"]["score"]
        alerts.append(f"embedding drift (domain-classifier ROC-AUC {auc:.3f})")
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "evidently_version": evidently.__version__,
        "mode": inputs.mode,
        "subset": subset,
        "sample_method": inputs.sample_method,
        "reference_path": inputs.reference_path,
        "current_path": inputs.current_path,
        "n_reference": int(len(inputs.reference)),
        "n_current": int(len(inputs.current)),
        "drift_detected": bool(dataset_drift or emb_flag or tab["drifted_columns"]),
        "dataset_drift": dataset_drift,
        "feature_drift_share": feature_share,
        "tabular": tab,
        "predictions": pred,
        "embeddings": embeddings,
        "columns": columns,
        "alerts": alerts,
    }


def run(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    inputs = resolve_inputs(args)
    logger.info("Reference %d rows (%s) vs current %d rows (%s) [mode=%s]",
                len(inputs.reference), inputs.reference_path, len(inputs.current),
                inputs.current_path, inputs.mode)
    snapshot, context = build_report(inputs, args.subset, args.pca_components)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path, json_path = out_dir / "drift_report.html", out_dir / "drift_summary.json"
    snapshot.save_html(str(html_path))
    summary = summarize(snapshot, inputs, context, args.subset)
    summary["report_html"] = html_path.as_posix()
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Drift detected: %s | alerts: %s", summary["drift_detected"],
                summary["alerts"] or "none")
    logger.info("Wrote %s (%.1f MB) and %s", html_path, html_path.stat().st_size / 2**20,
                json_path)
    if args.fail_on_drift and summary["drift_detected"]:
        raise SystemExit(2)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate an Evidently drift report.")
    p.add_argument("--model-type", choices=MODEL_TYPES, default="multimodal")
    p.add_argument("--subset", choices=SUBSETS, default="all",
                   help="Column groups to compare (default: all)")
    p.add_argument("--reference", type=Path, default=None)
    p.add_argument("--current", type=Path, default=None)
    p.add_argument("--generate-sample", action="store_true",
                   help="Create a domain-shifted batch in data/drift_samples/ and compare it")
    p.add_argument("--n-samples", type=int, default=200)
    p.add_argument("--split-csv", type=Path, default=Path("data/processed/test.csv"),
                   help="Images used by --generate-sample")
    p.add_argument("--synthetic-if-missing", action="store_true",
                   help="Use synthetic reference/current data if inputs are missing (CI)")
    p.add_argument("--drift-dir", type=Path, default=DEFAULT_DRIFT_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    p.add_argument("--pca-components", type=int, default=PCA_COMPONENTS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fail-on-drift", action="store_true", help="Exit with code 2 on drift")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        summary = run(argv)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    print(json.dumps({k: summary[k] for k in ("mode", "drift_detected", "alerts")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
