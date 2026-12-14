# syntax=docker/dockerfile:1
# -----------------------------------------------------------------------------
# HAM10000 multimodal classifier: production CPU serving image (Gradio + ONNX Runtime)
#
# Build from the REPO ROOT (context must include configs/, src/, app/, artifacts/):
#   docker build -f app/Dockerfile -t ham10000-app .
#   docker build -f app/Dockerfile --build-arg ARTIFACTS_DIR=path/to/bundle -t ham10000-app .
# Run:
#   docker run --rm -p 7860:7860 ham10000-app
#   docker run --rm -p 7860:7860 -e HF_TOKEN=... -e HF_DATASET_REPO=user/ham-logs ham10000-app
#
# The bundle dir must contain model.onnx, tabular_prep.joblib, calibration.json
# (and optionally onnx_export.json); see `python -m src.export_onnx`.
# -----------------------------------------------------------------------------
FROM python:3.12-slim

ARG ARTIFACTS_DIR=artifacts/multimodal

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    HAM_ARTIFACTS_DIR=/app/artifacts/multimodal \
    HAM_LOG_PATH=/app/logs/production_logs.parquet \
    HOME=/home/user

# Non-root runtime user (UID 1000, also the Hugging Face Spaces convention).
RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin user

WORKDIR /app

# Dependencies first for better layer caching.
COPY app/requirements.txt /tmp/requirements.txt
RUN pip install --no-compile -r /tmp/requirements.txt && rm /tmp/requirements.txt

# Application code + configs + exported model bundle (no training data, no .pt weights).
COPY --chown=1000:1000 configs/ ./configs/
COPY --chown=1000:1000 src/ ./src/
COPY --chown=1000:1000 app/ ./app/
COPY --chown=1000:1000 ${ARTIFACTS_DIR}/ ./artifacts/multimodal/

RUN mkdir -p /app/logs && chown -R 1000:1000 /app/logs

USER 1000

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=4)" || exit 1

CMD ["python", "-m", "app.app"]
