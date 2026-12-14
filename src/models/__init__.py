"""Models, losses, baselines and calibration for multimodal HAM10000 classification.

Submodules:
    losses       -- ``FocalLoss`` + ``build_loss`` (focal / weighted CE)
    multimodal   -- ``TabularMLP``, ``GatedFusion``, ``MultimodalLesionNet`` (ConvNeXt + tabular)
    baselines    -- ``TabularLightGBMBaseline`` (tabular-only), ``ImageOnlyConvNeXt`` (image-only)
    calibration  -- ``compute_ece`` (reliability bins) + ``TemperatureScaler``
"""
