"""ConvNeXt-Tiny 기반 WikiArt 스타일(기법) 분류."""

from __future__ import annotations

import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import torch
import torch.nn as nn
from django.conf import settings
from PIL import Image
from torchvision import transforms

from training.models import build_model


@dataclass
class PredictionResult:
    style: str
    confidence: float
    top_k: list[dict[str, float]]
    model_loaded: bool
    message: str = ""


class StyleClassifier:
    _instance: StyleClassifier | None = None

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: nn.Module | None = None
        self.idx_to_class: dict[int, str] = {}
        self.image_size = 224
        self.model_name = "convnext_tiny"
        self.model_backend = "torchvision"
        self.model_loaded = False
        self.load_error = ""
        self._transform = transforms.Compose(
            [
                transforms.Resize(int(self.image_size * 1.14)),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        self._load()

    @classmethod
    def get(cls, force_reload: bool = False) -> StyleClassifier:
        if force_reload or cls._instance is None or not cls._instance.model_loaded:
            cls._instance = cls()
        return cls._instance

    def _load(self):
        checkpoint_path = Path(settings.MODEL_CHECKPOINT)
        label_map_path = Path(settings.LABEL_MAP_PATH)

        if not checkpoint_path.exists():
            self.load_error = (
                f"모델 파일이 없습니다: {checkpoint_path}\n"
                "먼저 `python training/finetune_convnext_wikiart.py` 를 실행하세요."
            )
            return

        try:
            checkpoint = torch.load(
                checkpoint_path, map_location=self.device, weights_only=False
            )
            idx_to_class = checkpoint.get("idx_to_class", {})
            if not idx_to_class and checkpoint.get("class_to_idx"):
                class_to_idx = checkpoint["class_to_idx"]
                idx_to_class = {v: k for k, v in class_to_idx.items()}
            if isinstance(idx_to_class, dict):
                self.idx_to_class = {int(k): str(v) for k, v in idx_to_class.items()}
            self.image_size = checkpoint.get("image_size", 224)
            self.model_name = checkpoint.get("model_name", "convnext_tiny")
            self.model_backend = checkpoint.get("model_backend", "torchvision")

            if label_map_path.exists():
                with label_map_path.open(encoding="utf-8") as f:
                    label_map = json.load(f)
                if not self.idx_to_class and "idx_to_class" in label_map:
                    self.idx_to_class = {
                        int(k): v for k, v in label_map["idx_to_class"].items()
                    }
                self.image_size = label_map.get("image_size", self.image_size)
                self.model_name = label_map.get("model_name", self.model_name)
                self.model_backend = label_map.get("model_backend", self.model_backend)

            num_classes = len(self.idx_to_class)
            if num_classes == 0:
                raise ValueError("label map이 비어 있습니다.")

            self._transform = transforms.Compose(
                [
                    transforms.Resize(int(self.image_size * 1.14)),
                    transforms.CenterCrop(self.image_size),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )

            model = build_model(
                num_classes,
                {
                    "backend": self.model_backend,
                    "name": self.model_name,
                    "dropout": 0.3,
                    "pretrained": False,
                },
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            model.to(self.device)
            self.model = model
            self.model_loaded = True
        except Exception as exc:
            self.load_error = f"모델 로드 실패: {exc}"

    def predict(self, image_bytes: bytes, top_k: int = 5) -> PredictionResult:
        if not self.model_loaded or self.model is None:
            return PredictionResult(
                style="",
                confidence=0.0,
                top_k=[],
                model_loaded=False,
                message=self.load_error or "모델이 로드되지 않았습니다.",
            )

        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        tensor = self._transform(image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            if self.device.type == "cuda":
                with torch.autocast(device_type="cuda"):
                    logits = self.model(tensor)
            else:
                logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0]

        values, indices = torch.topk(probs, min(top_k, len(self.idx_to_class)))
        top_list = [
            {
                "style": self.idx_to_class[int(idx.item())],
                "confidence": round(float(val.item()) * 100, 2),
            }
            for val, idx in zip(values, indices)
        ]

        best = top_list[0]
        return PredictionResult(
            style=best["style"],
            confidence=best["confidence"],
            top_k=top_list,
            model_loaded=True,
        )
