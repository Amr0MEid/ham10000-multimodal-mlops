"""Verify / download the raw HAM10000 dataset into ``data/raw/``.

Expected layout (either image layout works)::

    data/raw/
        HAM10000_metadata.csv
        HAM10000_images_part_1/ISIC_*.jpg
        HAM10000_images_part_2/ISIC_*.jpg
        images/ISIC_*.jpg            # alternative flat layout

Behaviour:
  1. Existing files are verified first; if valid, nothing is downloaded.
  2. Otherwise an optional download is attempted (Kaggle and/or Hugging Face) using
     strict network timeouts (<= 30 s per blocking socket operation) so it never hangs.
  3. If no credentials / source are available, a clear instructional error is raised.

CLI:
    python -m src.data.download                      # verify, auto-download if creds exist
    python -m src.data.download --source none        # verify only
    python -m src.data.download --source kaggle
    python -m src.data.download --source huggingface --hf-repo <org>/<dataset>
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.data.config import DEFAULT_DATA_CONFIG_PATH, DataConfig, load_data_config
from src.data.validate import REQUIRED_METADATA_COLUMNS, build_image_index

logger = logging.getLogger(__name__)

MAX_TIMEOUT_S = 30
KAGGLE_DATASET = "kmader/skin-cancer-mnist-ham10000"
KAGGLE_API_URL = "https://www.kaggle.com/api/v1/datasets/download/{dataset}"
HF_REPO_ENV = "HAM10000_HF_REPO"
SOURCES = ("auto", "kaggle", "huggingface", "none")
_USER_AGENT = "ham10000-multimodal-mlops/0.1"
_CHUNK = 1 << 20  # 1 MiB

MANUAL_INSTRUCTIONS = """\
HAM10000 is not available locally and could not be downloaded automatically.

Option A - Kaggle (automatic):
  1. Create an API token at https://www.kaggle.com/settings  ("Create New Token").
  2. Either save it to  %USERPROFILE%\\.kaggle\\kaggle.json  (~/.kaggle/kaggle.json)
     or set env vars  KAGGLE_USERNAME  and  KAGGLE_KEY.
  3. Run:  python -m src.data.download --source kaggle

Option B - Hugging Face mirror (automatic, requires `pip install huggingface-hub`):
  python -m src.data.download --source huggingface --hf-repo <org>/<dataset>
  (the repo must contain HAM10000_metadata.csv and the image folders; set
   HF_TOKEN for gated/private repos; or set env var HAM10000_HF_REPO)

Option C - Manual download:
  Download from https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
  or https://doi.org/10.7910/DVN/DBW86T (Harvard Dataverse) and place into {raw_dir}:
      {raw_dir}/HAM10000_metadata.csv
      {raw_dir}/HAM10000_images_part_1/*.jpg
      {raw_dir}/HAM10000_images_part_2/*.jpg      (or all images in {raw_dir}/images/)
  Then verify with:  python -m src.data.download --source none
"""


class DatasetNotAvailableError(RuntimeError):
    """Raised when HAM10000 is missing and cannot be obtained automatically."""


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
@dataclass
class RawDataStatus:
    raw_dir: Path
    metadata_path: Path
    metadata_ok: bool = False
    n_metadata_rows: int = 0
    image_dirs_found: list[Path] = field(default_factory=list)
    n_images_found: int = 0
    missing_image_ids: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return (
            self.metadata_ok
            and self.n_metadata_rows > 0
            and not self.missing_image_ids
            and not self.problems
        )

    def summary(self) -> str:
        lines = [
            f"raw_dir: {self.raw_dir}",
            f"metadata: {self.metadata_path} ({'ok' if self.metadata_ok else 'NOT OK'}, "
            f"{self.n_metadata_rows} rows)",
            f"image dirs found: {[p.name for p in self.image_dirs_found] or 'none'} "
            f"({self.n_images_found} images)",
        ]
        if self.missing_image_ids:
            preview = ", ".join(self.missing_image_ids[:5])
            lines.append(f"missing/empty images: {len(self.missing_image_ids)} (e.g. {preview})")
        lines += [f"problem: {p}" for p in self.problems]
        return "\n".join(lines)


def verify_raw_data(config: DataConfig) -> RawDataStatus:
    """Fast presence check: metadata readable with required columns, and every
    ``image_id`` resolves to a non-empty image file. (Full PIL decoding lives in
    :mod:`src.data.validate`.)
    """
    status = RawDataStatus(raw_dir=config.raw_dir, metadata_path=config.metadata_path)

    if not config.metadata_path.is_file():
        status.problems.append(f"metadata file not found: {config.metadata_path}")
    else:
        try:
            meta = pd.read_csv(config.metadata_path)
        except Exception as exc:
            status.problems.append(f"metadata unreadable: {exc}")
            meta = None
        if meta is not None:
            missing_cols = [c for c in REQUIRED_METADATA_COLUMNS if c not in meta.columns]
            if missing_cols:
                status.problems.append(f"metadata missing columns: {missing_cols}")
            else:
                status.metadata_ok = True
                status.n_metadata_rows = len(meta)

    status.image_dirs_found = [p for p in config.image_dir_paths if p.is_dir()]
    if not status.image_dirs_found:
        status.problems.append(
            f"no image directory found (looked for {list(config.image_dirs)} in {config.raw_dir})"
        )
    index = build_image_index(status.image_dirs_found, ext=config.image_ext)
    status.n_images_found = len(index)

    if status.metadata_ok and status.image_dirs_found:
        for image_id in meta[config.image_id_col].astype(str):  # type: ignore[index]
            p = index.get(image_id)
            if p is None or p.stat().st_size == 0:
                status.missing_image_ids.append(image_id)
    return status


# --------------------------------------------------------------------------- #
# Kaggle
# --------------------------------------------------------------------------- #
def _kaggle_credentials() -> tuple[str, str] | None:
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if user and key:
        return user, key
    cfg_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    token = cfg_dir / "kaggle.json"
    if token.is_file():
        try:
            data = json.loads(token.read_text(encoding="utf-8"))
            if data.get("username") and data.get("key"):
                return data["username"], data["key"]
        except (OSError, ValueError) as exc:
            logger.warning("Could not read %s: %s", token, exc)
    return None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Surface redirects as HTTPError so auth headers are not forwarded to the CDN."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


def _stream_to_file(resp, dest: Path) -> None:
    total = int(resp.headers.get("Content-Length") or 0)
    done, next_report = 0, 0.0
    with dest.open("wb") as fh:
        while chunk := resp.read(_CHUNK):
            fh.write(chunk)
            done += len(chunk)
            if total and done / total >= next_report:
                logger.info("  downloaded %.0f%% (%d MiB)", 100 * done / total, done >> 20)
                next_report += 0.1


def _extract_ham10000_zip(zip_path: Path, config: DataConfig) -> int:
    """Extract only the metadata CSV and image folders (case-sensitive, zip-slip safe).

    Skips extra files (e.g. ``hmnist_*.csv``) and lowercase duplicate folders present
    in the Kaggle archive.
    """
    allowed = {config.metadata_file, *config.image_dirs}
    raw_root = config.raw_dir.resolve()
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            if ".." in parts:
                continue
            start = next((i for i, part in enumerate(parts) if part in allowed), None)
            if start is None:
                continue
            dest = config.raw_dir.joinpath(*parts[start:])
            if raw_root not in dest.resolve().parents:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, _CHUNK)
            n += 1
    return n


def download_from_kaggle(
    config: DataConfig,
    credentials: tuple[str, str],
    dataset: str = KAGGLE_DATASET,
    timeout: float = MAX_TIMEOUT_S,
) -> None:
    """Download + extract the Kaggle HAM10000 archive (~5 GB) into ``config.raw_dir``."""
    config.raw_dir.mkdir(parents=True, exist_ok=True)
    token = base64.b64encode(f"{credentials[0]}:{credentials[1]}".encode()).decode()
    req = urllib.request.Request(
        KAGGLE_API_URL.format(dataset=dataset),
        headers={"Authorization": f"Basic {token}", "User-Agent": _USER_AGENT},
    )
    opener = urllib.request.build_opener(_NoRedirect())
    logger.info("Requesting Kaggle dataset %s (timeout=%ss)...", dataset, timeout)
    try:
        resp = opener.open(req, timeout=timeout)
    except urllib.error.HTTPError as err:
        if err.code in (301, 302, 303, 307, 308) and err.headers.get("Location"):
            cdn_req = urllib.request.Request(
                err.headers["Location"], headers={"User-Agent": _USER_AGENT}
            )
            resp = urllib.request.urlopen(cdn_req, timeout=timeout)
        elif err.code in (401, 403):
            raise DatasetNotAvailableError(
                f"Kaggle rejected the request (HTTP {err.code}). Check your API token and "
                f"that you can access https://www.kaggle.com/datasets/{dataset}."
            ) from err
        else:
            raise

    zip_path = config.raw_dir / ".ham10000_download.zip"
    try:
        with resp:
            _stream_to_file(resp, zip_path)
        logger.info("Extracting %s ...", zip_path.name)
        n = _extract_ham10000_zip(zip_path, config)
        logger.info("Extracted %d files into %s", n, config.raw_dir)
    finally:
        zip_path.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Hugging Face
# --------------------------------------------------------------------------- #
def download_from_huggingface(
    config: DataConfig, repo_id: str, timeout: float = MAX_TIMEOUT_S
) -> None:
    """Snapshot-download a HF dataset repo mirroring the raw HAM10000 layout."""
    # Must be set before huggingface_hub reads its constants.
    os.environ["HF_HUB_ETAG_TIMEOUT"] = str(int(timeout))
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = str(int(timeout))
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise DatasetNotAvailableError(
            "huggingface-hub is not installed. Run: pip install huggingface-hub "
            '(or pip install -e ".[app]")'
        ) from exc

    config.raw_dir.mkdir(parents=True, exist_ok=True)
    patterns = [config.metadata_file, *[f"{d}/*" for d in config.image_dirs]]
    logger.info("Downloading HF dataset %s (timeout=%ss)...", repo_id, timeout)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(config.raw_dir),
        allow_patterns=patterns,
        etag_timeout=timeout,
    )


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def ensure_ham10000(
    config: DataConfig,
    *,
    source: str = "auto",
    force: bool = False,
    hf_repo: str | None = None,
    kaggle_dataset: str = KAGGLE_DATASET,
    timeout: float = MAX_TIMEOUT_S,
) -> RawDataStatus:
    """Ensure HAM10000 is present in ``config.raw_dir``; download if needed and possible.

    Args:
        source: ``auto`` (try Kaggle if credentials exist, then HF if a repo is given),
            ``kaggle``, ``huggingface`` or ``none`` (verify only).
        force: re-download even if local files are valid.
        timeout: per-socket-operation timeout in seconds (capped at 30).

    Raises:
        DatasetNotAvailableError: with step-by-step instructions if data is unavailable.
    """
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    timeout = max(1.0, min(float(timeout), MAX_TIMEOUT_S))
    hf_repo = hf_repo or os.environ.get(HF_REPO_ENV)

    status = verify_raw_data(config)
    if status.is_valid and not force:
        logger.info(
            "HAM10000 already present and valid (%d images) - skipping download.",
            status.n_metadata_rows,
        )
        return status

    instructions = MANUAL_INSTRUCTIONS.format(raw_dir=config.raw_dir.as_posix())
    if source == "none":
        raise DatasetNotAvailableError(f"{status.summary()}\n\n{instructions}")

    attempts: list[str] = []
    for src in ("kaggle", "huggingface") if source == "auto" else (source,):
        try:
            if src == "kaggle":
                creds = _kaggle_credentials()
                if creds is None:
                    attempts.append("kaggle: no credentials (KAGGLE_USERNAME/KAGGLE_KEY or kaggle.json)")
                    continue
                download_from_kaggle(config, creds, kaggle_dataset, timeout)
            else:
                if not hf_repo:
                    attempts.append(f"huggingface: no repo id (--hf-repo or ${HF_REPO_ENV})")
                    continue
                download_from_huggingface(config, hf_repo, timeout)
        except Exception as exc:  # network / auth / archive errors -> try next source
            logger.warning("%s download failed: %s", src, exc)
            attempts.append(f"{src}: {type(exc).__name__}: {exc}")
            continue

        status = verify_raw_data(config)
        if status.is_valid:
            logger.info("HAM10000 downloaded via %s and verified.", src)
            return status
        attempts.append(f"{src}: downloaded but verification failed:\n{status.summary()}")

    raise DatasetNotAvailableError(
        "Attempts:\n  - " + "\n  - ".join(attempts) + f"\n\n{instructions}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify / download HAM10000 into data/raw.")
    parser.add_argument("--config", default=str(DEFAULT_DATA_CONFIG_PATH))
    parser.add_argument("--source", choices=SOURCES, default="auto")
    parser.add_argument("--hf-repo", default=None, help=f"HF dataset repo id (or ${HF_REPO_ENV}).")
    parser.add_argument("--kaggle-dataset", default=KAGGLE_DATASET)
    parser.add_argument("--timeout", type=float, default=MAX_TIMEOUT_S)
    parser.add_argument("--force", action="store_true", help="Re-download even if valid.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_data_config(args.config)
    try:
        status = ensure_ham10000(
            cfg,
            source=args.source,
            force=args.force,
            hf_repo=args.hf_repo,
            kaggle_dataset=args.kaggle_dataset,
            timeout=args.timeout,
        )
    except DatasetNotAvailableError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    print(status.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
