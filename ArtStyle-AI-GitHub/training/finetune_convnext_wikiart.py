"""
WikiArt + ConvNeXt 파인튜닝 스크립트.

사용법:
  python training/finetune_convnext_wikiart.py
  python training/finetune_convnext_wikiart.py --config training/config_convnext_base.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from training.dataset import (  # noqa: E402
    WikiArtDataset,
    build_transforms,
    build_wikiart_index,
    compute_class_weights,
    make_weighted_sampler,
    split_samples,
)
from training.models import build_model  # noqa: E402


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    scaler,
    train: bool,
    grad_accum_steps: int = 1,
):
    model.train(train)
    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        optimizer.zero_grad(set_to_none=True) if train else None
        for step, (images, labels) in enumerate(
            tqdm(loader, leave=False, desc="train" if train else "eval")
        ):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with autocast(enabled=scaler is not None):
                outputs = model(images)
                batch_loss = criterion(outputs, labels)
                loss = batch_loss / grad_accum_steps if train and grad_accum_steps > 1 else batch_loss

            if train:
                if scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
                    if scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            total_loss += batch_loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description="WikiArt ConvNeXt 파인튜닝")
    parser.add_argument(
        "--config",
        default="training/config.yaml",
        help="설정 YAML 경로 (기본: ConvNeXt-Tiny)",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    cfg = load_config(config_path)
    model_cfg = cfg["model"]
    model_name = model_cfg["name"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    grad_accum = train_cfg.get("gradient_accumulation_steps", 1)
    out_dir = PROJECT_ROOT / cfg["output"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Config: {config_path.name}")
    print(f"Model: {model_name} ({model_cfg.get('backend', 'torchvision')})")
    print(f"Image size: {data_cfg['image_size']} | batch: {train_cfg['batch_size']} x accum {grad_accum}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    data_root = Path(data_cfg["root_dir"])
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root

    index = build_wikiart_index(
        root_dir=data_root,
        label_column=data_cfg["label_column"],
        metadata_csv=data_cfg.get("metadata_csv", "classes.csv"),
        images_subdir=data_cfg.get("images_subdir", ""),
        min_samples_per_class=data_cfg.get("min_samples_per_class", 50),
    )
    num_classes = len(index.class_to_idx)
    print(f"클래스 수: {num_classes}, 샘플 수: {len(index.samples)}")
    print("클래스별 샘플 (상위 5):", sorted(index.class_counts.items(), key=lambda x: -x[1])[:5])

    train_samples, val_samples, test_samples = split_samples(
        index,
        val_ratio=data_cfg.get("val_ratio", 0.15),
        test_ratio=data_cfg.get("test_ratio", 0.05),
        random_seed=data_cfg.get("random_seed", 42),
    )

    train_tf = build_transforms(data_cfg["image_size"], cfg.get("augmentation", {}), train=True)
    eval_tf = build_transforms(data_cfg["image_size"], cfg.get("augmentation", {}), train=False)

    train_ds = WikiArtDataset(train_samples, index.class_to_idx, train_tf)
    val_ds = WikiArtDataset(val_samples, index.class_to_idx, eval_tf)
    test_ds = WikiArtDataset(test_samples, index.class_to_idx, eval_tf)

    sampler = None
    shuffle = True
    if train_cfg.get("use_weighted_sampler", True):
        sampler = make_weighted_sampler(train_samples, index.class_to_idx)
        shuffle = False

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=shuffle,
        sampler=sampler,
        num_workers=train_cfg.get("num_workers", 4),
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg.get("num_workers", 4),
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg.get("num_workers", 4),
        pin_memory=device.type == "cuda",
    )

    model = build_model(num_classes, model_cfg)
    model = model.to(device)
    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Parameters: {param_count:.1f}M")

    class_weights = None
    if train_cfg.get("use_class_weights", True):
        class_weights = compute_class_weights(train_samples, num_classes, index.class_to_idx).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=train_cfg.get("label_smoothing", 0.1),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg.get("weight_decay", 0.05),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_cfg["epochs"]
    )

    use_amp = train_cfg.get("amp", True) and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)

    label_map = {
        "class_to_idx": index.class_to_idx,
        "idx_to_class": {str(k): v for k, v in index.idx_to_class.items()},
        "label_column": data_cfg["label_column"],
        "image_size": data_cfg["image_size"],
        "model_name": model_cfg["name"],
        "model_backend": model_cfg.get("backend", "torchvision"),
    }
    with (out_dir / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)

    best_val_acc = 0.0
    patience_counter = 0
    patience = train_cfg.get("early_stopping_patience", 4)
    history = []

    for epoch in range(1, train_cfg["epochs"] + 1):
        start = time.time()
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler,
            train=True,
            grad_accum_steps=grad_accum,
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer, device, None, train=False
        )
        scheduler.step()

        elapsed = time.time() - start
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(record)
        print(
            f"Epoch {epoch}/{train_cfg['epochs']} ({elapsed:.1f}s) | "
            f"train acc {train_acc:.4f} | val acc {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "class_to_idx": index.class_to_idx,
                "idx_to_class": index.idx_to_class,
                "image_size": data_cfg["image_size"],
                "model_name": model_cfg["name"],
                "model_backend": model_cfg.get("backend", "torchvision"),
                "val_acc": val_acc,
            }
            torch.save(checkpoint, out_dir / "best_model.pt")
            print(f"  → best model saved (val acc {val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping.")
                break

    with (out_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    ckpt = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_loss, test_acc = run_epoch(
        model, test_loader, criterion, optimizer, device, None, train=False
    )
    print(f"Test accuracy: {test_acc:.4f}")

    summary = {
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "num_classes": num_classes,
        "num_train": len(train_samples),
        "num_val": len(val_samples),
        "num_test": len(test_samples),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"완료. 모델: {out_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
