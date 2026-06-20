"""학습 유틸: EMA, layer-wise LR decay, Mixup, TTA."""

from __future__ import annotations

import copy
from typing import Iterable

import torch
import torch.nn as nn
from torch.amp import autocast


class ModelEMA:
    """Exponential Moving Average — 일반화 성능 향상."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9999,
        device: torch.device | None = None,
        use_cpu: bool = False,
    ):
        self.decay = decay
        self.use_cpu = use_cpu
        ema_device = torch.device("cpu") if use_cpu else (device or next(model.parameters()).device)
        self.device = ema_device
        self.module = copy.deepcopy(model).to(ema_device)
        self.module.eval()
        for param in self.module.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        model_state = model.state_dict()
        ema_state = self.module.state_dict()
        for key, ema_val in ema_state.items():
            model_val = model_state[key].detach()
            if self.use_cpu:
                model_val = model_val.to(ema_val.device, non_blocking=True)
            if ema_val.dtype.is_floating_point:
                ema_val.copy_(ema_val * self.decay + model_val * (1.0 - self.decay))
            else:
                ema_val.copy_(model_val)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """검증용: EMA 가중치를 학습 모델에 적용하고 원본 state를 반환."""
        backup = {key: value.detach().clone() for key, value in model.state_dict().items()}
        ema_state = {
            key: value.to(model.device, non_blocking=True) if value.device != model.device else value
            for key, value in self.module.state_dict().items()
        }
        model.load_state_dict(ema_state, strict=True)
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]):
        model.load_state_dict(backup, strict=True)


def build_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    layer_decay: float,
) -> list[dict]:
    """
    timm ConvNeXt용 layer-wise learning rate decay.
    하위 블록은 작은 LR, head는 base_lr.
    """
    num_layers = 0
    for name, _ in model.named_parameters():
        if not name.startswith("head") and "blocks" in name:
            parts = name.split(".")
            for i, part in enumerate(parts):
                if part == "blocks" and i + 1 < len(parts) and parts[i + 1].isdigit():
                    num_layers = max(num_layers, int(parts[i + 1]) + 1)
    num_layers = max(num_layers, 12) + 1  # stem + head 포함

    groups: dict[tuple[int, bool], dict] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith("head") or "classifier" in name:
            layer_id = num_layers
        elif name.startswith("stem"):
            layer_id = 0
        elif "blocks" in name:
            layer_id = 0
            parts = name.split(".")
            for i, part in enumerate(parts):
                if part == "blocks" and i + 1 < len(parts) and parts[i + 1].isdigit():
                    layer_id = int(parts[i + 1]) + 1
                    break
        else:
            layer_id = num_layers - 1

        no_decay = param.ndim <= 1 or name.endswith(".bias") or "gamma" in name
        key = (layer_id, no_decay)
        if key not in groups:
            scale = layer_decay ** (num_layers - layer_id)
            groups[key] = {
                "params": [],
                "lr": base_lr * scale,
                "weight_decay": 0.0 if no_decay else weight_decay,
            }
        groups[key]["params"].append(param)

    return sorted(groups.values(), key=lambda g: g["lr"])


def build_mixup_fn(num_classes: int, mixup_cfg: dict):
    from timm.data.mixup import Mixup

    if not mixup_cfg.get("enabled", True):
        return None

    return Mixup(
        mixup_alpha=mixup_cfg.get("mixup_alpha", 0.8),
        cutmix_alpha=mixup_cfg.get("cutmix_alpha", 1.0),
        cutmix_minmax=mixup_cfg.get("cutmix_minmax"),
        prob=mixup_cfg.get("prob", 0.5),
        switch_prob=mixup_cfg.get("switch_prob", 0.5),
        mode=mixup_cfg.get("mode", "batch"),
        label_smoothing=mixup_cfg.get("label_smoothing", 0.1),
        num_classes=num_classes,
    )


@torch.no_grad()
def predict_with_tta(model: nn.Module, images: torch.Tensor, device: torch.device, use_amp: bool):
    """수평 뒤집기 TTA로 logits 평균."""
    model.eval()
    views = [images, torch.flip(images, dims=[3])]
    logits_sum = None

    for view in views:
        view = view.to(device, non_blocking=True)
        with autocast("cuda", enabled=use_amp and device.type == "cuda"):
            logits = model(view)
        logits_sum = logits if logits_sum is None else logits_sum + logits

    return logits_sum / len(views)


def freeze_backbone(model: nn.Module):
    for name, param in model.named_parameters():
        if name.startswith("head") or "classifier" in name:
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)


def unfreeze_all(model: nn.Module):
    for param in model.parameters():
        param.requires_grad_(True)


def count_trainable_params(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
