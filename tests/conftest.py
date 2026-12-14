"""Shared pytest setup: keep every test fully offline and quiet."""

import os

# Fail fast instead of reaching Hugging Face Hub (timm weights) during tests.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# Albumentations' PyPI update check and MLflow's agent hint are noise in CI.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
