# HAM10000 Multimodal MLOps

**Leak-free, calibrated, monitored skin lesion classification that fuses dermoscopic images
(ConvNeXt-Tiny) with clinical metadata (age, sex, anatomical site), built as a complete,
tested MLOps pipeline: data validation → training → calibration → ONNX → Gradio/Docker →
drift monitoring → CI/CD.**

[![CI tests](https://github.com/Amr0MEid/ham10000-multimodal-mlops/actions/workflows/ci_tests.yml/badge.svg)](https://github.com/Amr0MEid/ham10000-multimodal-mlops/actions/workflows/ci_tests.yml)
[![Drift monitor](https://github.com/Amr0MEid/ham10000-multimodal-mlops/actions/workflows/drift_monitor.yml/badge.svg)](https://github.com/Amr0MEid/ham10000-multimodal-mlops/actions/workflows/drift_monitor.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/tests-122%20passing-brightgreen)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

> [!WARNING]
> Research and education project. **Not a medical device** and not intended for diagnosis.

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Clinical & MLOps challenges](#2-clinical--mlops-challenges)
3. [Architecture](#3-architecture)
4. [Repository structure](#4-repository-structure)
5. [Installation & local setup](#5-installation--local-setup)
6. [Data pipeline & StratifiedGroupKFold](#6-data-pipeline--stratifiedgroupkfold)
7. [Models: multimodal gated fusion vs baselines](#7-models-multimodal-gated-fusion-vs-baselines)
8. [Focal loss & temperature scaling](#8-focal-loss--temperature-scaling-ece)
9. [Benchmark results](#9-benchmark-results)
10. [Dual-input ONNX export & EigenCAM](#10-dual-input-onnx-export--eigencam)
11. [Gradio app, HF Dataset logger & Docker](#11-gradio-app-hf-dataset-logger--docker)
12. [Drift monitoring with Evidently](#12-drift-monitoring-with-evidently)
13. [CI/CD](#13-cicd)
14. [Testing](#14-testing)
15. [Limitations, data license & citation](#15-limitations-data-license--citation)

---

## 1. Project overview

[HAM10000](https://doi.org/10.1038/sdata.2018.161) contains 10,015 dermoscopic images of 7,470
pigmented skin lesions across 7 diagnoses (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`),
each with clinical metadata. This repository trains and serves three comparable models from one
codebase:

| Model | Inputs | Purpose |
|---|---|---|
| **Multimodal (main)** | image + age/sex/site | ConvNeXt-Tiny + Tabular MLP + **gated fusion** |
| Image-only | image | Same ConvNeXt-Tiny backbone, no metadata |
| Tabular-only | age/sex/site | LightGBM on the same preprocessed features |

Highlights:

- **Zero lesion leakage**: `StratifiedGroupKFold` on `lesion_id`, asserted in code and tests.
- **Imbalance-aware training**: focal loss + class weights, Macro-F1 early stopping,
  differential learning rates, AMP, warmup + cosine schedule.
- **Calibrated probabilities**: temperature scaling with ECE and reliability diagrams.
- **Portable inference**: dual-input / triple-output ONNX (`logits`, `embeddings`,
  `cam_features`) with **≤ 1e-4** PyTorch↔ONNX Runtime parity (trained model: logits and
  embeddings < 2e-6). The serving stack has **no PyTorch dependency**.
- **Explainability**: gradient-free **EigenCAM** heatmaps computed from ONNX outputs.
- **Production loop**: Gradio app → Parquet prediction logs (optionally mirrored to a Hugging
  Face Dataset) → **Evidently** drift reports on metadata, predictions and fused embeddings →
  weekly GitHub Actions job.
- **Reproducible**: typed YAML configs, Pandera validation, MLflow tracking, 122 offline tests.

**Results** (Colab Pro GPU, lesion-grouped held-out test split, [details](#9-benchmark-results)):
multimodal fusion Macro-F1 **0.784** (melanoma F1 0.68) · image-only 0.774 (melanoma F1 0.60)
· tabular-only LightGBM 0.232. Calibrated test ECE is 0.031 for fusion and 0.024 for image-only.

## 2. Clinical & MLOps challenges

| Challenge | Why it matters on HAM10000 | How this repo handles it |
|---|---|---|
| **Lesion-level leakage** | 10,015 images come from only 7,470 lesions, so many lesions have several near-identical images. Image-level splits put them in both train and test (in the EDA's synthetic-fallback run, ≈39% of validation images leak). | `StratifiedGroupKFold` grouped by `lesion_id`, `assert_no_lesion_overlap`, 40 leakage/validation tests |
| **Severe class imbalance** | `nv` ≈ 67% vs `df` ≈ 1.1% (≈58:1). Predicting only `nv` gives 67% accuracy but Macro-F1 ≈ 0.11. | Focal loss (γ = 2) + inverse-sqrt class weights, Macro-F1 model selection, balanced accuracy, OvR PR-AUC |
| **Calibration** | Deep nets trained on imbalanced data are over-confident, so raw softmax scores are poor risk estimates. | Temperature scaling on validation logits; ECE/MCE before vs after; reliability diagrams |
| **Domain shift** | Multi-source data (different clinics, devices, demographics). New sites change lighting, focus, age and site mix. | Evidently drift on tabular inputs, predictions and **embeddings** (domain-classifier AUC); simulated shift generator |
| **Missing / messy metadata** | Missing ages, `unknown` sex/site, unseen categories at inference. | `age_is_missing` indicator + train-median imputation, string normalisation, `handle_unknown="ignore"` |
| **Train/serve skew** | Different preprocessing or frameworks in production. | The same fitted `TabularPreprocessor` ships with the model; ONNX parity tests; metadata embedded in the ONNX file |

## 3. Architecture

```mermaid
flowchart LR
    subgraph DATA["Data"]
        RAW["HAM10000 raw<br/>metadata CSV + JPEGs"] --> VAL["Pandera schema +<br/>image integrity checks"]
        VAL --> SPLIT["StratifiedGroupKFold<br/>by lesion_id"]
    end
    subgraph TRAIN["Training (Colab GPU / local)"]
        SPLIT --> PREP["TabularPreprocessor<br/>(fit on train only)"]
        SPLIT --> AUG["Albumentations<br/>train / eval transforms"]
        PREP --> MODELS["Multimodal fusion<br/>Image-only<br/>Tabular LightGBM"]
        AUG --> MODELS
        MODELS --> CAL["Temperature scaling<br/>(val logits)"]
        CAL --> EVAL["Evaluate: Macro-F1, PR-AUC,<br/>ECE, reliability, confusion"]
        MODELS -. params & metrics .-> MLF[("MLflow<br/>sqlite:///mlflow.db")]
    end
    subgraph SERVE["Serving"]
        CAL --> ONNX["Dual-input ONNX<br/>logits, embeddings, cam_features"]
        ONNX --> APP["Gradio app (Docker)<br/>calibrated probs + EigenCAM"]
        APP --> LOGS[("production_logs.parquet")]
        LOGS -. optional .-> HF[("Hugging Face Dataset")]
    end
    subgraph MON["Monitoring"]
        EVAL --> REF[("reference_embeddings.parquet<br/>train + val")]
        REF --> DRIFT["Evidently drift report<br/>tabular, predictions, embeddings"]
        LOGS --> DRIFT
        GHA["GitHub Actions<br/>weekly schedule"] --> DRIFT
    end
```

Model architecture:

```mermaid
flowchart LR
    IMG["image (B,3,224,224)"] --> CNX["ConvNeXt-Tiny<br/>(timm, ImageNet)"]
    CNX --> FMAP["feature map (B,768,7,7)<br/>cam_features"]
    FMAP --> POOL["avg-pool + LayerNorm<br/>(B,768)"]
    TAB["tabular (B,20)<br/>age, age_is_missing,<br/>one-hot sex & site"] --> MLP["Tabular MLP<br/>Linear-LN-GELU x2 (B,32)"]
    POOL --> GMU["Gated fusion (GMU)<br/>z = sigmoid(W[x_img; x_tab])<br/>h = z*tanh(W_i x_img) + (1-z)*tanh(W_t x_tab)"]
    MLP --> GMU
    GMU --> EMB["fused embedding (B,256)"]
    EMB --> HEAD["Dropout + Linear"]
    HEAD --> LOG["logits (B,7)"]
```

## 4. Repository structure

```text
ham10000-multimodal-mlops/
├── configs/
│   ├── data_config.yaml        # paths, classes, columns, image size, split settings
│   └── train_config.yaml       # model, optimizer, loss, baselines, calibration, export, tracking
├── src/
│   ├── data/                   # download.py · validate.py (Pandera + PIL) · split.py (SGKF)
│   ├── features/               # tabular_prep.py · augmentations.py · dataset.py · config.py
│   ├── models/                 # multimodal.py · baselines.py · losses.py · calibration.py · factory.py
│   ├── train.py                # one CLI for multimodal | image_only | tabular_lgbm
│   ├── evaluate.py             # metrics, plots, predictions, reference embeddings
│   ├── export_onnx.py          # dual-input ONNX export + parity check
│   ├── metrics.py · pipeline.py · tracking.py
├── app/
│   ├── app.py                  # Gradio Blocks UI (create_app / main)
│   ├── inference.py            # torch-free ONNX inference, EigenCAM, overlay
│   ├── logging_utils.py        # Parquet logger + optional HF Dataset mirroring
│   ├── Dockerfile · requirements.txt
├── monitoring/
│   ├── generate_drift_report.py
│   └── reports/                # drift_report.html + drift_summary.json (git-ignored)
├── notebooks/
│   ├── 01_eda_ham10000.ipynb   # EDA (real data or labelled synthetic fallback)
│   └── 02_colab_training.ipynb # Colab Pro GPU end-to-end runner
├── tests/                      # 122 offline pytest tests
├── .github/workflows/          # ci_tests.yml · drift_monitor.yml
├── data/                       # raw/ processed/ drift_samples/ (git-ignored)
└── artifacts/                  # trained models & reports (git-ignored)
```

## 5. Installation & local setup

Requires **Python ≥ 3.10**. CI and Docker use 3.12; development was verified on 3.14.

```bash
git clone https://github.com/Amr0MEid/ham10000-multimodal-mlops.git
cd ham10000-multimodal-mlops
python -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\activate

# Optional, CPU-only machines: install the small CPU PyTorch wheels first
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -e ".[dev]"              # core + pytest/ruff
pip install -e ".[dev,app,monitoring]"   # + Gradio, Evidently (needed for the full test suite)
pip install -e ".[notebooks]"        # + Jupyter kernel tooling for the EDA notebook
```

Optional extras: `app` (gradio, matplotlib, huggingface-hub), `monitoring` (evidently),
`tracking` (wandb), `notebooks` (ipykernel, nbclient).

### End-to-end in six commands

```bash
python -m src.data.download --source kaggle          # or place files manually (see below)
python -m src.data.split                             # validate + leak-free splits
python -m src.train --model-type multimodal --device cuda
python -m src.evaluate --model-type multimodal --device cuda
python -m src.export_onnx                            # artifacts/multimodal/model.onnx
python -m app.app                                    # http://127.0.0.1:7860
```

On a GPU-less laptop, use **[`notebooks/02_colab_training.ipynb`](notebooks/02_colab_training.ipynb)**
([open in Colab](https://colab.research.google.com/github/Amr0MEid/ham10000-multimodal-mlops/blob/main/notebooks/02_colab_training.ipynb))
on Colab Pro. It clones the repo and downloads HAM10000 **directly on the Colab VM** through the
Kaggle API, using `kaggle.json` from `MyDrive/kaggle.json` or a file upload, so the 2.6 GB
dataset never touches your laptop. It then trains and evaluates all three models, exports ONNX,
and copies `artifacts/` + `data/processed/reference_embeddings.parquet` to
`MyDrive/ham10000_artifacts/`, laid out like the repo so it can be dropped into your local
repo root.

## 6. Data pipeline & StratifiedGroupKFold

1. **Download / verify** (`src/data/download.py`). Existing files are checked first. Optional
   Kaggle (`KAGGLE_USERNAME`/`KAGGLE_KEY` or `~/.kaggle/kaggle.json`) or Hugging Face mirror
   download uses ≤ 30 s socket timeouts and prints step-by-step manual instructions when
   credentials are missing.
2. **Validate** (`src/data/validate.py`). A Pandera schema checks `lesion_id`, unique
   `image_id`, `dx` ∈ 7 classes, `dx_type`, nullable `age` ∈ [0, 120], `sex`, `localization`.
   Every image is resolved across `HAM10000_images_part_{1,2}/` or `images/` and must exist, be
   non-empty and decode cleanly with PIL, so truncated JPEGs are caught.
3. **Split** (`src/data/split.py`). `StratifiedGroupKFold(n_splits=5)` groups by `lesion_id`
   and stratifies by `dx`; fold 0 = validation, fold 1 = test, the rest = train (≈ 60/20/20).
   Labels are mapped deterministically (`akiec=0 … vasc=6`), lesion overlap is asserted to be
   zero for every pair of splits, and `train/val/test.csv` + `label_map.json` are written to
   `data/processed/`.

The [EDA notebook](notebooks/01_eda_ham10000.ipynb) quantifies why this matters: in its
synthetic-fallback run (published HAM10000 class and lesion counts), image-level
`StratifiedKFold` leaks about 39% of validation images through shared lesions, while the grouped
split leaks 0% and keeps class proportions intact. Re-run it on the real metadata to get the
exact figure.

## 7. Models: multimodal gated fusion vs baselines

**Tabular features** (`TabularPreprocessor`, fitted on the train split only):
`age_is_missing` is added *before* median imputation, then age is standardised; `sex` and
`localization` are normalised (case, whitespace, null-like → `unknown`) and one-hot encoded with
`handle_unknown="ignore"`. Output: finite `float32` `(N, 20)`.

**Multimodal fusion** (`src/models/multimodal.py`). A timm `convnext_tiny` backbone
(ImageNet-pretrained, drop-path 0.1) produces a 768-d embedding. A LayerNorm-based Tabular MLP
produces a 32-d embedding (LayerNorm instead of BatchNorm so batch-size-1 serving matches
training). A **Gated Multimodal Unit** learns, per sample and per dimension, how much to trust
each modality:

$$
z = \sigma\big(W_z[x_{img}; x_{tab}]\big), \qquad
h = z \odot \tanh(W_i x_{img}) + (1 - z) \odot \tanh(W_t x_{tab})
$$

**Training** (`src/train.py`):
- AdamW with differential learning rates: backbone 1e-4, tabular/fusion/head 1e-3, no weight
  decay on norms and biases;
- optional backbone freezing for the first N epochs;
- linear warmup followed by cosine annealing;
- AMP on CUDA and gradient clipping;
- early stopping on validation **Macro-F1**, restoring the best epoch.

**Baselines** from the same CLI and features:
- **`tabular_lgbm`**: LightGBM with balanced class weights and early stopping. It always returns
  7-class probabilities.
- **`image_only`**: the same ConvNeXt-Tiny backbone and head, with no metadata.

## 8. Focal loss & temperature scaling (ECE)

**Focal loss**, computed in log-space for numerical stability, with per-class weights
$\alpha_t$ from inverse-sqrt class frequencies:

$$
\mathcal{L}_{focal} = -\alpha_t\,(1 - p_t)^{\gamma}\,\log p_t, \qquad \gamma = 2
$$

`build_loss` also supports weighted cross-entropy (`type: weighted_ce`) with label smoothing.

**Temperature scaling** learns one scalar $T > 0$ (parameterised as $\exp(\log T)$, fitted
with L-BFGS on validation NLL) so that $\mathrm{softmax}(z / T)$ is calibrated without changing
the predicted class. It never makes NLL worse; if fitting fails, it falls back to $T = 1$.
Calibration quality is reported as

$$
\mathrm{ECE} = \sum_{b=1}^{15} \frac{n_b}{N}\,\big|\mathrm{acc}(b) - \mathrm{conf}(b)\big|
$$

`src/evaluate.py` writes `eval_report.json` (Macro/Weighted-F1, balanced accuracy, OvR PR-AUC
and ROC-AUC, NLL, ECE/MCE before and after calibration, per-class metrics),
`confusion_matrix.png`, `reliability_diagram.png` and `predictions.csv`.

## 9. Benchmark results

All three models were trained on a **Colab Pro GPU** with
[`02_colab_training.ipynb`](notebooks/02_colab_training.ipynb), using the lesion-grouped split
(train 6,004 / val 2,014 / test 1,997 images, zero shared lesions) and a single seed (42).
Numbers come from `artifacts/<model_type>/eval_report.json`. Image models use 224 px and
20 epochs each (about 12.8 min of training per model).

**Held-out test split** (calibrated probabilities; best value per column in bold):

| Model | Macro-F1 | Balanced Acc. | Weighted-F1 | Accuracy | Macro PR-AUC (OvR) | Macro ROC-AUC | Mel. recall | Mel. F1 | ECE (pre → post T) | NLL (pre → post T) |
|---|---|---|---|---|---|---|---|---|---|---|
| Tabular-only (LightGBM) | 0.232 | 0.339 | 0.496 | 0.414 | 0.252 | 0.767 | 0.205 | 0.223 | 0.075 (no T) | 1.468 |
| Image-only (ConvNeXt-Tiny) | 0.774 | **0.777** | 0.849 | 0.847 | **0.848** | **0.973** | 0.658 | 0.601 | 0.064 → **0.024** | 0.472 → 0.415 |
| **Multimodal gated fusion** | **0.784** | 0.769 | **0.874** | **0.874** | 0.830 | 0.969 | **0.680** | **0.679** | **0.020** → 0.031 | 0.416 → **0.415** |

**Validation split** (used for early stopping and for fitting the temperature):

| Model | Macro-F1 | Balanced Acc. | Macro PR-AUC | ECE (pre → post T) | Temperature T | Best epoch |
|---|---|---|---|---|---|---|
| Tabular-only (LightGBM) | 0.200 | 0.271 | 0.236 | 0.090 | n/a | 64 boosting rounds |
| Image-only (ConvNeXt-Tiny) | **0.724** | **0.722** | **0.781** | 0.075 → **0.019** | 1.673 | 16 / 20 |
| Multimodal gated fusion | 0.707 | 0.689 | 0.777 | 0.026 → 0.027 | 1.167 | 20 / 20 |

Per-class **test F1** (support in brackets):

| Model | akiec (68) | bcc (85) | bkl (226) | df (28) | mel (219) | nv (1336) | vasc (35) |
|---|---|---|---|---|---|---|---|
| Tabular-only | 0.190 | 0.207 | 0.224 | 0.100 | 0.223 | 0.641 | 0.039 |
| Image-only | 0.618 | 0.766 | 0.758 | **0.808** | 0.601 | 0.921 | **0.944** |
| Multimodal | **0.633** | **0.837** | **0.772** | 0.750 | **0.679** | **0.940** | 0.877 |

**Interpretation:**
- **Metadata alone is weak, images carry the signal.** Tabular-only LightGBM reaches Macro-F1
  0.23, only about twice the 0.11 of always predicting `nv`. Both image models reach 0.77–0.78,
  which matches the EDA: age and site are informative but far from sufficient.
- **Fusion helps the main clinical target, but the overall gain is small and mixed.** On the test
  split the multimodal model is best on Macro-F1 (+1.0 pt), weighted-F1 (+2.4), accuracy (+2.8)
  and especially **melanoma**: F1 0.60 → 0.68, with precision 0.55 → 0.68 at similar recall.
  The image-only model is slightly better on balanced accuracy, PR-AUC and validation Macro-F1,
  and on the tiny `df` (28) and `vasc` (35) classes. With one seed and these class sizes,
  1–2 point differences are within run-to-run noise, so we do **not** claim fusion is
  significantly better overall.
- **Calibration.** The image-only model was over-confident (T = 1.67), and temperature scaling
  cut its test ECE from 0.064 to 0.024. The multimodal model was already well calibrated before
  scaling (ECE 0.020, T = 1.17). Its T minimises validation NLL (NLL is unchanged at 0.415), but
  binned ECE rises slightly to 0.031. 15-bin ECE on about 2k samples is noisy, so both models end
  up well calibrated.
- **Headroom.** The multimodal model's best epoch was the last one (20/20), so a longer schedule
  is the obvious next experiment, along with multi-seed runs or 5-fold CV reporting mean ± std.

Reference point: always predicting `nv` gives ≈ 67% accuracy but Macro-F1 ≈ 0.11.

## 10. Dual-input ONNX export & EigenCAM

`python -m src.export_onnx` wraps the multimodal model as
`(image, tabular) → (logits, embeddings, cam_features)` and exports it with PyTorch's
`torch.export`-based exporter:
- opset 18, dynamic `batch` axis;
- validated with `onnx.checker.check_model(full_check=True)`;
- checked against ONNX Runtime at batch sizes 1 and 3 on all three outputs, with tolerance
  `export.onnx.parity_atol` (**1e-4**).

Measured parity for the trained 224 px model (`artifacts/multimodal/onnx_export.json`):

| Output | Shape | Max \|PyTorch − ONNX Runtime\| |
|---|---|---|
| `logits` | (B, 7) | **1.7e-6** |
| `embeddings` | (B, 256) | **1.3e-6** |
| `cam_features` | (B, 768, 7, 7) | **3.4e-5** (batch 1), 2.9e-5 (batch 3) |

Logits and embeddings agree to under 2e-6, so predictions and logged embeddings are effectively
identical. The raw, un-normalised last-stage feature maps pick up a little more float32
accumulation error across 18 ConvNeXt blocks, which is why the production tolerance is 1e-4. The
random-init 64 px models in the unit tests still meet the stricter 1e-5.

Classes, image size, normalisation, tabular feature names and the temperature are embedded in the
ONNX metadata and in `onnx_export.json`. Logits are exported **uncalibrated** by default (apply
`softmax(logits / T)`); `--apply-temperature` bakes `T` into the graph, and the app never applies
it twice.

**EigenCAM.** ONNX graphs carry no gradients, so Grad-CAM is not available at serving time.
The app projects the last ConvNeXt stage (`cam_features`, `768×7×7`) onto its first principal
component, giving a gradient-free, class-agnostic saliency map, and overlays it on the lesion
with a colormap (NumPy + Pillow + Matplotlib only).

## 11. Gradio app, HF Dataset logger & Docker

```bash
python -m app.app --artifacts-dir artifacts/multimodal     # http://127.0.0.1:7860
```

- **UI** (`app/app.py`): image upload, a *synthetic demo sample* button (no dataset needed),
  age with an *unknown* toggle, sex, site. It returns calibrated probabilities, the EigenCAM
  overlay and a details panel. Missing artifacts produce step-by-step instructions instead of a
  stack trace.
- **Torch-free serving** (`app/inference.py`): ONNX Runtime + NumPy + Pillow + the fitted
  preprocessor. A test asserts `torch` is never imported.
- **Prediction logging** (`app/logging_utils.py`): every request is appended to
  `production_logs.parquet` with timestamp, model version (ONNX hash), inputs, probabilities,
  fused embedding and image brightness/contrast, using the same columns as the drift reference.
  When `HF_TOKEN` **and** `HF_DATASET_REPO` are set, logs are uploaded to a private Hugging Face
  Dataset in a background thread every `HF_UPLOAD_EVERY` predictions (default 10). Upload
  failures never affect inference.

**Docker** (`python:3.12-slim`, CPU-only serving dependencies, non-root UID 1000, port 7860,
health check):

```bash
docker build -f app/Dockerfile -t ham10000-app .
docker run --rm -p 7860:7860 ham10000-app
docker run --rm -p 7860:7860 -e HF_TOKEN=hf_xxx -e HF_DATASET_REPO=user/ham10000-logs ham10000-app
# custom bundle location:
docker build -f app/Dockerfile --build-arg ARTIFACTS_DIR=path/to/bundle -t ham10000-app .
```

The bundle needs `model.onnx`, `tabular_prep.joblib`, `calibration.json` (and optionally
`onnx_export.json`). `.dockerignore` keeps data, checkpoints and secrets out of the image.

## 12. Drift monitoring with Evidently

```bash
python -m monitoring.generate_drift_report                       # reference vs production logs
python -m monitoring.generate_drift_report --generate-sample     # simulated domain shift
python -m monitoring.generate_drift_report --synthetic-if-missing   # CI without data/artifacts
python -m monitoring.generate_drift_report --subset embeddings --fail-on-drift
```

- **Reference:** `data/processed/reference_embeddings.parquet` (train + val), written by
  `src.evaluate`: fused embeddings, calibrated probabilities, predictions and metadata.
- **Current:** `production_logs.parquet` from the app, or a **simulated shift batch**
  (`--generate-sample`). Held-out images get brightness/colour-cast, Gaussian blur, sensor noise
  or all three, and the metadata gets +15 years of age and a different anatomical-site mix. The
  batch goes through the ONNX model when available, with a synthetic embedding shift otherwise.
- **Evidently 0.7 report** (`monitoring/reports/drift_report.html` + `drift_summary.json`):
  - `DataDriftPreset` over **tabular** (`age`, `sex`, `localization`) and **prediction**
    (`pred_dx`, `confidence`, `prob_*`) columns;
  - **`EmbeddingsDrift`** on the fused embeddings with a domain-classifier method (ROC-AUC,
    threshold 0.55) and a per-component ratio method;
  - per-component drift on the top-8 PCA components for readable plots.

  The JSON summary lists drifted columns per group, embedding scores and human-readable alerts.

Example (synthetic CI run): `age` and `localization` drift detected, `sex` correctly unflagged,
embedding domain-classifier ROC-AUC 0.938.

## 13. CI/CD

| Workflow | Trigger | What it does |
|---|---|---|
| [`ci_tests.yml`](.github/workflows/ci_tests.yml) | push / PR to `main`/`master`, manual | Python 3.12, CPU PyTorch wheels, `pip install -e ".[dev,app,monitoring]"`, `ruff check src tests app monitoring notebooks`, `pytest tests/ -v` (fully offline) |
| [`drift_monitor.yml`](.github/workflows/drift_monitor.yml) | weekly (Mon 06:00 UTC), manual with `subset` / `model_type` / `fail_on_drift` inputs | CPU PyTorch + `.[monitoring]`, `generate_drift_report --synthetic-if-missing`, job summary, uploads `monitoring/reports/` as an artifact (30-day retention) |

Experiment tracking uses **MLflow** (`sqlite:///mlflow.db`, browse with
`mlflow ui --backend-store-uri sqlite:///mlflow.db`). W&B is optional (`--tracking wandb`), and
tracking failures fall back to no-op without interrupting training.

## 14. Testing

```bash
ruff check src tests app monitoring notebooks
pytest tests/ -v          # 122 tests, ~2 min on CPU, no network, no real data required
```

| Test module | # | Covers |
|---|---|---|
| `test_lesion_leakage.py` | 40 | Zero lesion overlap, same-lesion co-location, Pandera failures, missing/empty/corrupt/truncated images |
| `test_multimodal_shapes.py` | 51 | Train-only preprocessing, transforms, DataLoader alignment, model shapes and gradients, focal loss, temperature scaling, ECE, LightGBM |
| `test_onnx_parity.py` | 10 | ONNX checker, dynamic batch, < 1e-5 parity on all outputs (random-init models), offline train → evaluate → export for all three model types |
| `test_app_monitoring.py` | 21 | ONNX bundle inference, EigenCAM localisation, app build and logging, HF upload (mocked), torch-free serving, drift detection / no false drift |

All backbones in tests use `pretrained=False` and `HF_HUB_OFFLINE=1`. Synthetic JPEGs are
generated in `tmp_path`.

## 15. Limitations, data license & citation

- HAM10000 is mostly fair-skinned, multi-source dermoscopy. Performance on other skin types,
  devices or clinical photographs is **not established**.
- Metadata can act as a shortcut (site and age partly encode the data source), which is why
  tabular-only and image-only baselines and drift monitoring are part of the design.
- EigenCAM is class-agnostic saliency, not proof of the model's reasoning.
- Benchmarks come from a single seed and one lesion-grouped split (Section 9). Multi-seed or
  cross-validated estimates are needed before claiming small differences between models.

**Dataset.** HAM10000 is distributed via the
[Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) under a non-commercial Creative Commons
license. Review its terms before use. Data files are never committed to this repository.

> Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of
> multi-source dermatoscopic images of common pigmented skin lesions.* Sci. Data 5, 180161
> (2018). https://doi.org/10.1038/sdata.2018.161

**Code license:** [MIT](LICENSE).
