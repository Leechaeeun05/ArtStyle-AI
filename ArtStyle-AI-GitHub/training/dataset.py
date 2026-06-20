"""
WikiArt 데이터셋 로더.

Kaggle steubk/wikiart (https://www.kaggle.com/datasets/steubk/wikiart) 및
ArtGAN WikiArt 형식을 모두 지원합니다.

예상 디렉터리 구조 (Kaggle):
  data/wikiart/
    classes.csv          # filename, artist, genre, style, ...
    Impressionism/       # 스타일별 폴더
    Cubism/
    ...

또는 ArtGAN 형식:
  data/wikiart/
    style_class.txt
    style_train.csv
    style_val.csv
    images/...
"""

from __future__ import annotations

import ast
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class WikiArtIndex:
    samples: list[tuple[Path, str]]
    class_to_idx: dict[str, int]
    idx_to_class: dict[int, str]
    class_counts: dict[str, int]


def _find_metadata_csv(root: Path, label_column: str, preferred_name: str) -> Path:
    candidates = [
        root / preferred_name,
        root / f"{label_column}_train.csv",
        root / "metadata.csv",
        root / "wikiart.csv",
    ]
    for path in candidates:
        if path.exists():
            return path

    csv_files = list(root.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"메타데이터 CSV를 찾을 수 없습니다: {root}\n"
            "Kaggle wikiart의 classes.csv를 data/wikiart/ 에 넣어주세요."
        )
    return csv_files[0]


def _parse_wikiart_label(raw: str) -> str:
    """
    Kaggle steubk/wikiart classes.csv 형식 지원.
    예: "['Impressionism']", "['Abstract Expressionism', 'Expressionism']"
    """
    text = str(raw).strip()
    if not text or text.lower() in {"unknown", "nan", "none"}:
        return ""

    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list) and parsed:
                return str(parsed[0]).strip()
        except (SyntaxError, ValueError):
            pass

    return text


def _folder_name_to_label(folder_name: str) -> str:
    return folder_name.replace("_", " ").strip()


def _resolve_image_path(root: Path, images_subdir: str, raw_path: str) -> Path | None:
    raw = raw_path.strip().replace("\\", "/")
    candidates = [
        root / raw,
        root / images_subdir / raw if images_subdir else None,
        root / "images" / raw,
        root / Path(raw).name,
    ]
    for candidate in candidates:
        if candidate and candidate.exists():
            return candidate
    return None


def _load_from_classes_csv(
    root: Path,
    csv_path: Path,
    label_column: str,
    images_subdir: str,
) -> list[tuple[Path, str]]:
    df = pd.read_csv(csv_path)
    label_col = label_column
    if label_col not in df.columns:
        if label_column == "style" and "genre" in df.columns:
            label_col = "genre"
        else:
            aliases = {
                "style": ["Style", "art_style", "movement"],
                "genre": ["Genre", "art_genre"],
                "artist": ["Artist", "author"],
            }
            for alias in aliases.get(label_column, []):
                if alias in df.columns:
                    label_col = alias
                    break
            else:
                raise ValueError(
                    f"CSV에 '{label_column}' 컬럼이 없습니다. "
                    f"사용 가능: {list(df.columns)}"
                )

    path_col = None
    for name in ("filename", "file_name", "path", "image", "filepath"):
        if name in df.columns:
            path_col = name
            break
    if path_col is None:
        raise ValueError(
            f"이미지 경로 컬럼을 찾을 수 없습니다. 컬럼: {list(df.columns)}"
        )

    samples: list[tuple[Path, str]] = []
    for _, row in df.iterrows():
        label = _parse_wikiart_label(row[label_col])
        if not label:
            continue
        img_path = _resolve_image_path(root, images_subdir, str(row[path_col]))
        if img_path is None:
            continue
        samples.append((img_path, label))
    return samples


def _load_from_artgan_csv(
    root: Path,
    train_csv: Path,
    class_txt: Path,
) -> list[tuple[Path, str]]:
    idx_to_class: dict[int, str] = {}
    with class_txt.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            idx, name = line.split("\t", maxsplit=1)
            idx_to_class[int(idx)] = name.strip()

    samples: list[tuple[Path, str]] = []
    with train_csv.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            rel_path, class_idx = row[0], int(row[1])
            label = idx_to_class.get(class_idx)
            if not label:
                continue
            img_path = _resolve_image_path(root, "", rel_path)
            if img_path:
                samples.append((img_path, label))
    return samples


def _scan_style_folders(root: Path) -> list[tuple[Path, str]]:
    """CSV 없이 스타일명 폴더 구조만 있을 때 스캔."""
    samples: list[tuple[Path, str]] = []
    skip = {"images", "classes", "metadata", "__pycache__"}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name.lower() in skip:
            continue
        label = _folder_name_to_label(folder.name)
        for img in folder.rglob("*"):
            if img.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((img, label))
    return samples


def build_wikiart_index(
    root_dir: str | Path,
    label_column: str = "style",
    metadata_csv: str = "classes.csv",
    images_subdir: str = "",
    min_samples_per_class: int = 50,
) -> WikiArtIndex:
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"데이터 경로가 없습니다: {root}\n"
            "Kaggle에서 wikiart를 다운로드한 뒤 data/wikiart/ 에 압축 해제하세요."
        )

    samples: list[tuple[Path, str]] = []
    class_txt = root / f"{label_column}_class.txt"
    train_csv = root / f"{label_column}_train.csv"

    if class_txt.exists() and train_csv.exists():
        samples = _load_from_artgan_csv(root, train_csv, class_txt)
    else:
        csv_path = _find_metadata_csv(root, label_column, metadata_csv)
        samples = _load_from_classes_csv(root, csv_path, label_column, images_subdir)

    if not samples:
        samples = _scan_style_folders(root)

    if not samples:
        raise RuntimeError(
            f"유효한 이미지-레이블 쌍을 찾지 못했습니다: {root}\n"
            "classes.csv와 이미지 폴더 경로를 확인하세요."
        )

    counts: dict[str, int] = {}
    for _, label in samples:
        counts[label] = counts.get(label, 0) + 1

    valid_labels = {
        label for label, count in counts.items() if count >= min_samples_per_class
    }
    if not valid_labels:
        raise RuntimeError(
            f"min_samples_per_class={min_samples_per_class} 조건을 만족하는 "
            "클래스가 없습니다. 값을 낮춰보세요."
        )

    filtered = [(p, l) for p, l in samples if l in valid_labels]
    class_names = sorted(valid_labels)
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    idx_to_class = {i: name for name, i in class_to_idx.items()}
    filtered_counts = {label: counts[label] for label in class_names}

    return WikiArtIndex(
        samples=filtered,
        class_to_idx=class_to_idx,
        idx_to_class=idx_to_class,
        class_counts=filtered_counts,
    )


def split_samples(
    index: WikiArtIndex,
    val_ratio: float = 0.15,
    test_ratio: float = 0.05,
    random_seed: int = 42,
) -> tuple[list, list, list]:
    labels = [index.class_to_idx[label] for _, label in index.samples]
    train_val, test, train_val_labels, test_labels = train_test_split(
        index.samples,
        labels,
        test_size=test_ratio,
        random_state=random_seed,
        stratify=labels,
    )
    relative_val = val_ratio / (1 - test_ratio)
    train, val, _, _ = train_test_split(
        train_val,
        train_val_labels,
        test_size=relative_val,
        random_state=random_seed,
        stratify=train_val_labels,
    )
    return train, val, test


class WikiArtDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[Path, str]],
        class_to_idx: dict[str, int],
        transform: Callable | None = None,
    ):
        self.samples = samples
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label_name = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = self.class_to_idx[label_name]
        return image, label


def build_transforms(image_size: int, aug_config: dict, train: bool, use_timm: bool = False):
    if use_timm:
        return build_timm_transforms(image_size, aug_config, train)

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    if not train:
        return transforms.Compose(
            [
                transforms.Resize(int(image_size * 1.14)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                normalize,
            ]
        )

    cj = aug_config.get("color_jitter", {})
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=aug_config.get("horizontal_flip", 0.5)),
            transforms.ColorJitter(
                brightness=cj.get("brightness", 0.2),
                contrast=cj.get("contrast", 0.2),
                saturation=cj.get("saturation", 0.15),
                hue=cj.get("hue", 0.03),
            ),
            transforms.RandomRotation(degrees=aug_config.get("random_rotation", 5)),
            transforms.ToTensor(),
            normalize,
        ]
    )


def make_weighted_sampler(samples: list[tuple[Path, str]], class_to_idx: dict[str, int]):
    labels = [class_to_idx[label] for _, label in samples]
    class_counts = torch.bincount(torch.tensor(labels))
    class_weights = 1.0 / class_counts.float().clamp(min=1)
    sample_weights = class_weights[torch.tensor(labels)]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


def compute_class_weights(samples: list[tuple[Path, str]], num_classes: int, class_to_idx: dict[str, int]):
    counts = torch.zeros(num_classes, dtype=torch.float)
    for _, label in samples:
        counts[class_to_idx[label]] += 1
    weights = counts.sum() / (num_classes * counts.clamp(min=1))
    return weights


def build_timm_transforms(image_size: int, aug_config: dict, train: bool):
    """timm RandAugment + 384 해상도용 transform."""
    from timm.data import create_transform

    if train:
        return create_transform(
            input_size=(3, image_size, image_size),
            is_training=True,
            auto_augment=aug_config.get("auto_augment", "rand-m9-mstd0.5-inc1"),
            interpolation=aug_config.get("interpolation", "bicubic"),
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            re_prob=aug_config.get("random_erase", 0.25),
            re_mode=aug_config.get("random_erase_mode", "pixel"),
        )

    return create_transform(
        input_size=(3, image_size, image_size),
        is_training=False,
        interpolation=aug_config.get("interpolation", "bicubic"),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
