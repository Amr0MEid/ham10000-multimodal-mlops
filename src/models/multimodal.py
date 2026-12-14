"""Multimodal ConvNeXt + tabular network with gated fusion.

    image (B,3,H,W) --ConvNeXt--> fmap (B,768,H/32,W/32) --pool+norm--> img_emb (B,768) --+
                                                                                          |-> GatedFusion -> (B,fusion_dim) -> head -> logits (B,7)
    tabular (B,D_tab) --TabularMLP--> tab_emb (B,tab_out_dim) ---------------------------+
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import timm
import torch
from torch import nn

DEFAULT_BACKBONE = "convnext_tiny"


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def create_backbone(
    name: str = DEFAULT_BACKBONE, pretrained: bool = False, drop_path_rate: float = 0.0
) -> nn.Module:
    """timm feature extractor without classifier (``num_classes=0``).

    ``forward_features`` -> spatial map ``(B, C, H', W')``;
    ``forward_head(x, pre_logits=True)`` -> pooled + normed embedding ``(B, C)``.
    """
    return timm.create_model(
        name, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path_rate
    )


def build_param_groups(
    backbone: nn.Module,
    head_modules: Iterable[nn.Module],
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """AdamW param groups: differential LR (backbone vs head) and no weight decay for
    biases / normalisation parameters (``ndim <= 1``). Frozen params are skipped.
    """

    def split(params: Iterable[nn.Parameter]) -> tuple[list, list]:
        decay, no_decay = [], []
        for p in params:
            if p.requires_grad:
                (no_decay if p.ndim <= 1 else decay).append(p)
        return decay, no_decay

    bb_decay, bb_no = split(backbone.parameters())
    head_params = [p for m in head_modules for p in m.parameters()]
    hd_decay, hd_no = split(head_params)
    groups = [
        {"name": "backbone", "params": bb_decay, "lr": backbone_lr, "weight_decay": weight_decay},
        {"name": "backbone_no_decay", "params": bb_no, "lr": backbone_lr, "weight_decay": 0.0},
        {"name": "head", "params": hd_decay, "lr": head_lr, "weight_decay": weight_decay},
        {"name": "head_no_decay", "params": hd_no, "lr": head_lr, "weight_decay": 0.0},
    ]
    return [g for g in groups if g["params"]]


def _model_cfg(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Accept the ``model`` section or the full train config."""
    cfg = dict(cfg)
    return dict(cfg["model"]) if isinstance(cfg.get("model"), Mapping) else cfg


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class TabularMLP(nn.Module):
    """Two-layer MLP for clinical features. LayerNorm (not BatchNorm) so batch size 1
    inference and ONNX export behave identically to training."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, out_dim: int = 32, dropout: float = 0.3):
        super().__init__()
        if in_dim <= 0:
            raise ValueError(f"in_dim must be positive, got {in_dim}")
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GatedFusion(nn.Module):
    """Gated Multimodal Unit (Arevalo et al., 2017).

    ``h_img = tanh(W_i x_img)``, ``h_tab = tanh(W_t x_tab)``,
    ``z = sigmoid(W_z [x_img; x_tab])``, ``h = z * h_img + (1 - z) * h_tab``.

    The learned, per-dimension gate ``z`` decides how much each modality contributes
    for every sample (``z -> 1``: image-driven, ``z -> 0``: tabular-driven).
    """

    def __init__(self, img_dim: int, tab_dim: int, fusion_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.img_proj = nn.Linear(img_dim, fusion_dim)
        self.tab_proj = nn.Linear(tab_dim, fusion_dim)
        self.gate = nn.Linear(img_dim + tab_dim, fusion_dim)
        self.norm = nn.LayerNorm(fusion_dim)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = fusion_dim

    def forward(
        self, img: torch.Tensor, tab: torch.Tensor, return_gate: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h_img = torch.tanh(self.img_proj(img))
        h_tab = torch.tanh(self.tab_proj(tab))
        z = torch.sigmoid(self.gate(torch.cat([img, tab], dim=1)))
        fused = self.dropout(self.norm(z * h_img + (1.0 - z) * h_tab))
        return (fused, z) if return_gate else fused


# --------------------------------------------------------------------------- #
# Multimodal network
# --------------------------------------------------------------------------- #
class MultimodalLesionNet(nn.Module):
    """ConvNeXt image encoder + TabularMLP + GatedFusion + linear classifier.

    Args:
        num_tabular_features: ``TabularPreprocessor.output_dim``.
        pretrained: load ImageNet weights via timm (keep ``False`` for offline tests).
    """

    def __init__(
        self,
        num_tabular_features: int,
        num_classes: int = 7,
        backbone: str = DEFAULT_BACKBONE,
        pretrained: bool = False,
        fusion_dim: int = 256,
        tab_hidden_dim: int = 64,
        tab_out_dim: int = 32,
        dropout: float = 0.3,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_tabular_features = num_tabular_features
        self.backbone = create_backbone(backbone, pretrained, drop_path_rate)
        self.img_dim = int(self.backbone.num_features)
        self.tabular_mlp = TabularMLP(num_tabular_features, tab_hidden_dim, tab_out_dim, dropout)
        self.fusion = GatedFusion(self.img_dim, tab_out_dim, fusion_dim, dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(fusion_dim, num_classes))
        self.fusion_dim = fusion_dim

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        num_tabular_features: int,
        pretrained: bool | None = None,
    ) -> MultimodalLesionNet:
        """Build from ``train_config`` (full config or ``model`` section).
        ``pretrained`` overrides the config (use ``False`` in tests)."""
        m = _model_cfg(cfg)
        return cls(
            num_tabular_features=num_tabular_features,
            num_classes=int(m.get("num_classes", 7)),
            backbone=str(m.get("backbone", DEFAULT_BACKBONE)),
            pretrained=bool(m.get("pretrained", False)) if pretrained is None else pretrained,
            fusion_dim=int(m.get("fusion_dim", 256)),
            tab_hidden_dim=int(m.get("tab_hidden_dim", 64)),
            tab_out_dim=int(m.get("tab_out_dim", 32)),
            dropout=float(m.get("dropout", 0.3)),
            drop_path_rate=float(m.get("drop_path_rate", 0.0)),
        )

    # ------------------------------------------------------------------ #
    def forward_with_aux(
        self, image: torch.Tensor, tabular: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(logits (B,C), fused_embedding (B,fusion_dim), cam_feature_maps
        (B,768,H',W'))``; the feature maps are the last ConvNeXt stage before pooling."""
        fmap = self.backbone.forward_features(image)
        img_emb = self.backbone.forward_head(fmap, pre_logits=True)
        tab_emb = self.tabular_mlp(tabular)
        fused = self.fusion(img_emb, tab_emb)
        return self.head(fused), fused, fmap

    def forward(self, image: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(image, tabular)[0]

    @torch.no_grad()
    def modality_gate(self, image: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        """Per-sample gate values ``(B, fusion_dim)`` in (0, 1) (interpretability)."""
        img_emb = self.backbone.forward_head(self.backbone.forward_features(image), True)
        return self.fusion(img_emb, self.tabular_mlp(tabular), return_gate=True)[1]

    # ------------------------------------------------------------------ #
    def head_modules(self) -> list[nn.Module]:
        return [self.tabular_mlp, self.fusion, self.head]

    def get_param_groups(
        self, backbone_lr: float, head_lr: float, weight_decay: float = 0.05
    ) -> list[dict[str, Any]]:
        """Differential-LR param groups (backbone vs tabular/fusion/head)."""
        return build_param_groups(
            self.backbone, self.head_modules(), backbone_lr, head_lr, weight_decay
        )

    def freeze_backbone(self, freeze: bool = True) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = not freeze
