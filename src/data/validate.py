"""Validation for HAM10000: Pandera metadata schema + image resolution/integrity checks.

CLI:
    python -m src.data.validate [--config configs/data_config.yaml] [--no-decode]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from PIL import Image

try:  # pandera >= 0.24 exposes the pandas backend under `pandera.pandas`
    import pandera.pandas as pa
except ImportError:  # pragma: no cover - older pandera
    import pandera as pa

from src.data.config import DEFAULT_DATA_CONFIG_PATH, DataConfig, load_data_config

logger = logging.getLogger(__name__)

REQUIRED_METADATA_COLUMNS: tuple[str, ...] = (
    "lesion_id",
    "image_id",
    "dx",
    "dx_type",
    "age",
    "sex",
    "localization",
)
DX_TYPES: tuple[str, ...] = ("histo", "follow_up", "consensus", "confocal")
SEXES: tuple[str, ...] = ("male", "female", "unknown")
LOCALIZATIONS: tuple[str, ...] = (
    "abdomen",
    "acral",
    "back",
    "chest",
    "ear",
    "face",
    "foot",
    "genital",
    "hand",
    "lower extremity",
    "neck",
    "scalp",
    "trunk",
    "unknown",
    "upper extremity",
)
MAX_AGE = 120.0
_MAX_REPORTED_ISSUES = 20


class DataValidationError(ValueError):
    """Raised when HAM10000 metadata or images fail validation."""


# --------------------------------------------------------------------------- #
# Metadata schema
# --------------------------------------------------------------------------- #
def build_metadata_schema(classes: Sequence[str]) -> pa.DataFrameSchema:
    """Pandera schema for ``HAM10000_metadata.csv``.

    Extra columns are allowed (some HAM10000 mirrors ship e.g. a ``dataset`` column),
    but all :data:`REQUIRED_METADATA_COLUMNS` must be present and valid.
    """
    non_empty = pa.Check.str_length(min_value=1)
    return pa.DataFrameSchema(
        columns={
            "lesion_id": pa.Column(str, non_empty, nullable=False),
            "image_id": pa.Column(str, non_empty, nullable=False, unique=True),
            "dx": pa.Column(str, pa.Check.isin(list(classes)), nullable=False),
            "dx_type": pa.Column(str, pa.Check.isin(list(DX_TYPES)), nullable=False),
            # Real HAM10000 has ~57 missing ages -> nullable float, coerced from int.
            "age": pa.Column(
                float,
                [pa.Check.ge(0), pa.Check.le(MAX_AGE)],
                nullable=True,
                coerce=True,
            ),
            "sex": pa.Column(str, pa.Check.isin(list(SEXES)), nullable=False),
            "localization": pa.Column(str, pa.Check.isin(list(LOCALIZATIONS)), nullable=False),
        },
        strict=False,
        name="HAM10000_metadata",
    )


def validate_metadata(df: pd.DataFrame, classes: Sequence[str]) -> pd.DataFrame:
    """Validate metadata against the schema, returning the (coerced) DataFrame.

    Raises:
        DataValidationError: with a readable summary of all failure cases.
    """
    schema = build_metadata_schema(classes)
    try:
        return schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        cases = err.failure_cases
        cols = [c for c in ("column", "check", "failure_case", "index") if c in cases.columns]
        summary = cases[cols].head(_MAX_REPORTED_ISSUES).to_string(index=False)
        raise DataValidationError(
            f"HAM10000 metadata failed schema validation "
            f"({len(cases)} failure case(s)):\n{summary}"
        ) from err


def load_metadata(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Metadata file not found: {path}. Run `python -m src.data.download` first."
        )
    return pd.read_csv(path)


# --------------------------------------------------------------------------- #
# Image resolution & integrity
# --------------------------------------------------------------------------- #
def build_image_index(image_dirs: Iterable[str | Path], ext: str = ".jpg") -> dict[str, Path]:
    """Map ``image_id`` (file stem) -> path, scanning ``image_dirs`` in order.

    Missing directories are skipped. If the same id appears in several directories,
    the first occurrence wins.
    """
    ext = ext.lower()
    index: dict[str, Path] = {}
    for d in image_dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        with os.scandir(d) as it:
            for entry in it:
                if not entry.is_file():
                    continue
                stem, suffix = os.path.splitext(entry.name)
                if suffix.lower() != ext:
                    continue
                if stem in index:
                    logger.debug("Duplicate image %s in %s (keeping %s)", stem, d, index[stem])
                    continue
                index[stem] = Path(d) / entry.name
    return index


def resolve_image_paths(
    image_ids: Iterable[str], index: Mapping[str, Path]
) -> tuple[list[Path | None], list[str]]:
    """Resolve ids through ``index``. Returns (paths, missing_ids)."""
    paths: list[Path | None] = []
    missing: list[str] = []
    for image_id in image_ids:
        p = index.get(image_id)
        paths.append(p)
        if p is None:
            missing.append(image_id)
    return paths, missing


def check_image_file(path: str | Path | None, full_decode: bool = True) -> str | None:
    """Return ``None`` if the image is OK, otherwise a short issue description.

    ``Image.verify()`` catches header/structure corruption; ``full_decode`` additionally
    decodes pixel data, which catches truncated JPEGs.
    """
    if path is None:
        return "missing (not found in any image directory)"
    path = Path(path)
    if not path.is_file():
        return "missing (file does not exist)"
    if path.stat().st_size == 0:
        return "empty file (0 bytes)"
    try:
        with Image.open(path) as im:
            im.verify()
        if full_decode:
            with Image.open(path) as im:
                im.load()
    except Exception as exc:  # PIL raises a variety of exception types
        return f"corrupt ({type(exc).__name__}: {exc})"
    return None


@dataclass(frozen=True)
class ImageIssue:
    image_id: str
    path: Path | None
    issue: str


def check_images(
    image_ids: Sequence[str],
    paths: Sequence[Path | None],
    full_decode: bool = True,
    max_workers: int | None = None,
) -> list[ImageIssue]:
    """Check every image in parallel (PIL decoding releases the GIL)."""
    workers = max_workers or min(32, (os.cpu_count() or 1) + 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda p: check_image_file(p, full_decode), paths))
    return [
        ImageIssue(image_id, path, issue)
        for image_id, path, issue in zip(image_ids, paths, results, strict=True)
        if issue is not None
    ]


def validate_images(
    df: pd.DataFrame,
    image_dirs: Iterable[str | Path],
    *,
    image_id_col: str = "image_id",
    ext: str = ".jpg",
    full_decode: bool = True,
    path_col: str = "image_path",
) -> pd.DataFrame:
    """Resolve every ``image_id`` to a file and verify it opens cleanly.

    Returns a copy of ``df`` with a POSIX-style ``image_path`` column.

    Raises:
        DataValidationError: if any image is missing, empty or corrupt.
    """
    image_dirs = list(image_dirs)
    index = build_image_index(image_dirs, ext=ext)
    image_ids = df[image_id_col].astype(str).tolist()
    paths, _ = resolve_image_paths(image_ids, index)
    issues = check_images(image_ids, paths, full_decode=full_decode)

    if issues:
        lines = [f"  {i.image_id}: {i.issue}" for i in issues[:_MAX_REPORTED_ISSUES]]
        more = len(issues) - len(lines)
        if more > 0:
            lines.append(f"  ... and {more} more")
        raise DataValidationError(
            f"{len(issues)}/{len(image_ids)} image(s) failed integrity checks "
            f"(searched: {', '.join(str(d) for d in image_dirs)}):\n" + "\n".join(lines)
        )

    out = df.copy()
    out[path_col] = [p.as_posix() for p in paths]  # type: ignore[union-attr]
    return out


# --------------------------------------------------------------------------- #
# End-to-end
# --------------------------------------------------------------------------- #
def validate_dataset(
    config: DataConfig, *, metadata: pd.DataFrame | None = None, full_decode: bool = True
) -> pd.DataFrame:
    """Validate metadata + images for ``config``; returns metadata with ``image_path``."""
    df = metadata if metadata is not None else load_metadata(config.metadata_path)
    df = validate_metadata(df, config.classes)
    return validate_images(
        df,
        config.image_dir_paths,
        image_id_col=config.image_id_col,
        ext=config.image_ext,
        full_decode=full_decode,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate HAM10000 metadata and images.")
    parser.add_argument("--config", default=str(DEFAULT_DATA_CONFIG_PATH))
    parser.add_argument(
        "--no-decode",
        action="store_true",
        help="Skip full pixel decoding (faster; only header verification).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_data_config(args.config)
    try:
        df = validate_dataset(cfg, full_decode=not args.no_decode)
    except (DataValidationError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 1

    counts = df[cfg.target_col].value_counts().to_dict()
    logger.info(
        "OK: %d images, %d lesions, %d missing ages. Class counts: %s",
        len(df),
        df[cfg.group_col].nunique(),
        int(df["age"].isna().sum()),
        counts,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
