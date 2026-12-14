"""HAM10000 data ingestion, validation and leak-free splitting.

Submodules:
    config    -- typed loader for ``configs/data_config.yaml``
    download  -- verify / download raw HAM10000 files into ``data/raw/``
    validate  -- Pandera metadata schema + image integrity checks
    split     -- StratifiedGroupKFold (grouped by ``lesion_id``) train/val/test splits
"""
