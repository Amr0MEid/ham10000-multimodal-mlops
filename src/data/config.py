"""Typed loader for ``configs/data_config.yaml``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_DATA_CONFIG_PATH = Path("configs/data_config.yaml")

DEFAULT_CLASSES: tuple[str, ...] = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
DEFAULT_IMAGE_DIRS: tuple[str, ...] = (
    "HAM10000_images_part_1",
    "HAM10000_images_part_2",
    "images",
)


@dataclass(frozen=True)
class DataConfig:
    """Resolved data settings. Defaults mirror ``configs/data_config.yaml``."""

    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    drift_samples_dir: Path = Path("data/drift_samples")
    metadata_file: str = "HAM10000_metadata.csv"
    image_dirs: tuple[str, ...] = DEFAULT_IMAGE_DIRS
    image_ext: str = ".jpg"

    image_id_col: str = "image_id"
    group_col: str = "lesion_id"
    target_col: str = "dx"
    numerical_cols: tuple[str, ...] = ("age",)
    categorical_cols: tuple[str, ...] = ("sex", "localization")

    classes: tuple[str, ...] = DEFAULT_CLASSES
    image_size: int = 224

    n_splits: int = 5
    val_fold: int = 0
    test_fold: int = 1
    shuffle: bool = True
    random_state: int = 42

    extra: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def metadata_path(self) -> Path:
        return self.raw_dir / self.metadata_file

    @property
    def tabular_cols(self) -> tuple[str, ...]:
        return self.numerical_cols + self.categorical_cols

    @property
    def image_dir_paths(self) -> list[Path]:
        return [self.raw_dir / d for d in self.image_dirs]


def load_data_config(path: str | Path = DEFAULT_DATA_CONFIG_PATH) -> DataConfig:
    """Load ``data_config.yaml`` into a :class:`DataConfig`.

    Relative paths in the YAML are kept relative (resolved against the current
    working directory, i.e. the repository root when run via ``python -m``).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Data config not found: {path.resolve()}")

    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    paths = raw.get("paths", {})
    cols = raw.get("columns", {})
    tab = cols.get("tabular", {})
    image = raw.get("image", {})
    split = raw.get("split", {})
    d = DataConfig()

    return DataConfig(
        raw_dir=Path(paths.get("raw_dir", d.raw_dir)),
        processed_dir=Path(paths.get("processed_dir", d.processed_dir)),
        drift_samples_dir=Path(paths.get("drift_samples_dir", d.drift_samples_dir)),
        metadata_file=paths.get("metadata_file", d.metadata_file),
        image_dirs=tuple(paths.get("image_dirs", d.image_dirs)),
        image_ext=paths.get("image_ext", d.image_ext),
        image_id_col=cols.get("image_id", d.image_id_col),
        group_col=cols.get("group", d.group_col),
        target_col=cols.get("target", d.target_col),
        numerical_cols=tuple(tab.get("numerical", d.numerical_cols)),
        categorical_cols=tuple(tab.get("categorical", d.categorical_cols)),
        classes=tuple(raw.get("classes", d.classes)),
        image_size=int(image.get("size", d.image_size)),
        n_splits=int(split.get("n_splits", d.n_splits)),
        val_fold=int(split.get("val_fold", d.val_fold)),
        test_fold=int(split.get("test_fold", d.test_fold)),
        shuffle=bool(split.get("shuffle", d.shuffle)),
        random_state=int(split.get("random_state", d.random_state)),
        extra=raw,
    )
