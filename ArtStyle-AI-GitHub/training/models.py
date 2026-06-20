"""ConvNeXt 모델 팩토리 (torchvision + timm ImageNet-22K)."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import (
    ConvNeXt_Base_Weights,
    ConvNeXt_Large_Weights,
    ConvNeXt_Small_Weights,
    ConvNeXt_Tiny_Weights,
    convnext_base,
    convnext_large,
    convnext_small,
    convnext_tiny,
)

TORCHVISION_VARIANTS = {
    "convnext_tiny": (convnext_tiny, ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
    "convnext_small": (convnext_small, ConvNeXt_Small_Weights.IMAGENET1K_V1),
    "convnext_base": (convnext_base, ConvNeXt_Base_Weights.IMAGENET1K_V1),
    "convnext_large": (convnext_large, ConvNeXt_Large_Weights.IMAGENET1K_V1),
}

# timm ImageNet-22K ConvNeXt-XL 384x384 (논문: 87.8% / 350M / 179G)
TIMM_IN22K_XL_384 = "convnext_xlarge.fb_in22k_ft_in1k_384"


def _build_torchvision(num_classes: int, model_name: str, dropout: float, pretrained: bool):
    if model_name not in TORCHVISION_VARIANTS:
        supported = ", ".join(TORCHVISION_VARIANTS)
        raise ValueError(f"지원하지 않는 torchvision 모델: {model_name}. 사용 가능: {supported}")

    builder, weights_enum = TORCHVISION_VARIANTS[model_name]
    weights = weights_enum if pretrained else None
    model = builder(weights=weights)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def _build_timm(num_classes: int, model_name: str, dropout: float, pretrained: bool, grad_checkpoint: bool = False):
    import timm

    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout,
    )
    if grad_checkpoint and hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
    return model


def build_model(num_classes: int, model_cfg: dict):
    backend = model_cfg.get("backend", "torchvision")
    model_name = model_cfg["name"]
    dropout = model_cfg.get("dropout", 0.3)
    pretrained = model_cfg.get("pretrained", True)
    grad_checkpoint = model_cfg.get("grad_checkpointing", False)

    if backend == "timm":
        return _build_timm(num_classes, model_name, dropout, pretrained, grad_checkpoint)
    return _build_torchvision(num_classes, model_name, dropout, pretrained)


def build_convnext(num_classes: int, model_name: str, dropout: float, pretrained: bool):
    """하위 호환용."""
    return build_model(
        num_classes,
        {"backend": "torchvision", "name": model_name, "dropout": dropout, "pretrained": pretrained},
    )
