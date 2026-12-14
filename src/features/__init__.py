"""Multimodal feature engineering for HAM10000.

Submodules:
    config        -- feature/dataset settings from ``configs/train_config.yaml``
                     (validated against ``configs/data_config.yaml``)
    tabular_prep  -- train-only fitted ``TabularPreprocessor`` (age + one-hot categoricals)
    augmentations -- Albumentations train / eval transforms
    dataset       -- ``MultimodalDataset`` (image, tabular, label) + class weights
"""
