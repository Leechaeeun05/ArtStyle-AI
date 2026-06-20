"""학습 전 데이터·환경 검증 스크립트."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from training.dataset import build_wikiart_index, split_samples  # noqa: E402


def main() -> int:
    config_path = PROJECT_ROOT / "training" / "config.yaml"
    with config_path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    root = Path(data_cfg["root_dir"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root

    print("=" * 60)
    print("WikiArt 데이터 검증")
    print("=" * 60)
    print(f"데이터 경로: {root}")

    required = [root / data_cfg.get("metadata_csv", "classes.csv")]
    style_dirs = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
    print(f"CSV 존재: {required[0].exists()} ({required[0].name})")
    print(f"스타일 폴더 수: {len(style_dirs)}")

    index = build_wikiart_index(
        root_dir=root,
        label_column=data_cfg["label_column"],
        metadata_csv=data_cfg.get("metadata_csv", "classes.csv"),
        images_subdir=data_cfg.get("images_subdir", ""),
        min_samples_per_class=data_cfg.get("min_samples_per_class", 50),
    )

    train, val, test = split_samples(
        index,
        val_ratio=data_cfg.get("val_ratio", 0.15),
        test_ratio=data_cfg.get("test_ratio", 0.05),
        random_seed=data_cfg.get("random_seed", 42),
    )

    print(f"\n클래스 수: {len(index.class_to_idx)}")
    print(f"총 샘플: {len(index.samples):,}")
    print(f"  train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")
    print("\n클래스별 샘플 (상위 5):")
    for name, count in sorted(index.class_counts.items(), key=lambda x: -x[1])[:5]:
        print(f"  - {name}: {count:,}")

    print("\n[OK] 학습 준비 완료. train.ps1 또는 train.bat 실행하세요.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
