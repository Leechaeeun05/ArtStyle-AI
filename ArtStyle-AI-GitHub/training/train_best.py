"""
WikiArt 최고 정확도 파인튜닝.

ConvNeXt-XL 384 (IN-22K) + 아래 기법:
  - 2단계 학습 (head → full fine-tune)
  - Layer-wise LR decay
  - Mixup / CutMix
  - EMA (Exponential Moving Average)
  - TTA (horizontal flip) 검증/테스트
  - RandAugment + Random Erasing
  - Long-tail 대응 (WeightedSampler + class weights)

실행:
  python training/train_best.py
  python training/train_best.py --config training/config_best.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.amp import GradScaler, autocast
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
from training.utils import (  # noqa: E402
    ModelEMA,
    build_mixup_fn,
    build_param_groups,
    count_trainable_params,
    freeze_backbone,
    predict_with_tta,
    unfreeze_all,
)


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_scheduler(optimizer, base_lr: float, train_cfg: dict, steps_per_epoch: int, total_epochs: int):
    warmup_epochs = train_cfg.get("warmup_epochs", 0)
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch
    min_lr = base_lr * train_cfg.get("min_lr_ratio", 0.01)

    def lr_lambda(step: int):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr / base_lr + (1 - min_lr / base_lr) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_train_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scheduler,
    device,
    scaler,
    mixup_fn,
    grad_accum_steps: int,
    max_grad_norm: float,
    global_step: int,
    ema: ModelEMA | None = None,
):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    optimizer.zero_grad(set_to_none=True)

    for step, (images, labels) in enumerate(tqdm(loader, leave=False, desc="train")):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if mixup_fn is not None:
            images, labels = mixup_fn(images, labels)

        with autocast("cuda", enabled=scaler is not None):
            outputs = model(images)
            batch_loss = criterion(outputs, labels)
            loss = batch_loss / grad_accum_steps

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
            if scaler is not None:
                if max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1
            if ema is not None:
                ema.update(model)

        if mixup_fn is not None:
            total_loss += batch_loss.item() * images.size(0)
        else:
            total_loss += batch_loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = correct / max(total, 1) if mixup_fn is None else 0.0
    return total_loss / max(len(loader.dataset), 1), acc, global_step


@torch.no_grad()
def run_eval_with_ema(model, ema, val_loader, device, use_amp: bool, use_tta: bool):
    if ema is not None and ema.use_cpu:
        backup = ema.apply_to(model)
        try:
            return run_eval_epoch(model, val_loader, device, use_amp, use_tta)
        finally:
            ema.restore(model, backup)
    eval_model = ema.module if ema is not None else model
    return run_eval_epoch(eval_model, val_loader, device, use_amp, use_tta)


@torch.no_grad()
def run_eval_epoch(model, loader, device, use_amp: bool, use_tta: bool):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    for images, labels in tqdm(loader, leave=False, desc="eval"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if use_tta:
            outputs = predict_with_tta(model, images, device, use_amp)
        else:
            with autocast("cuda", enabled=use_amp and device.type == "cuda"):
                outputs = model(images)

        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def save_checkpoint(path: Path, model, index, data_cfg, model_cfg, val_acc, ema: ModelEMA | None):
    state = ema.module.state_dict() if ema is not None else model.state_dict()
    checkpoint = {
        "model_state_dict": state,
        "class_to_idx": index.class_to_idx,
        "idx_to_class": index.idx_to_class,
        "image_size": data_cfg["image_size"],
        "model_name": model_cfg["name"],
        "model_backend": model_cfg.get("backend", "torchvision"),
        "val_acc": val_acc,
        "use_ema": ema is not None,
    }
    torch.save(checkpoint, path)


def train_phase(
    phase_name: str,
    epochs: int,
    model,
    train_loader,
    val_loader,
    index,
    data_cfg,
    model_cfg,
    train_cfg,
    device,
    out_dir,
    ema: ModelEMA | None,
    mixup_fn,
    use_amp: bool,
    use_tta: bool,
    start_global_step: int = 0,
):
    grad_accum = train_cfg.get("gradient_accumulation_steps", 1)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * epochs

    if train_cfg.get("layer_decay") and phase_name == "phase2":
        base_lr = train_cfg["learning_rate"]
        param_groups = build_param_groups(
            model,
            base_lr,
            train_cfg.get("weight_decay", 0.05),
            train_cfg.get("layer_decay", 0.75),
        )
    else:
        base_lr = train_cfg.get("phase1_lr", train_cfg["learning_rate"]) if phase_name == "phase1" else train_cfg["learning_rate"]
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": base_lr}]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=train_cfg.get("weight_decay", 0.05))

    if mixup_fn is not None:
        from timm.loss import SoftTargetCrossEntropy
        criterion = SoftTargetCrossEntropy()
    else:
        class_weights = None
        if train_cfg.get("use_class_weights", True):
            labels = [index.class_to_idx[l] for _, l in train_loader.dataset.samples]
            num_classes = len(index.class_to_idx)
            counts = torch.zeros(num_classes)
            for label in labels:
                counts[label] += 1
            class_weights = counts.sum() / (num_classes * counts.clamp(min=1))
            class_weights = class_weights.to(device)
        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=train_cfg.get("label_smoothing", 0.1),
        )

    scheduler = build_scheduler(optimizer, base_lr, train_cfg, steps_per_epoch, epochs)
    scaler = GradScaler("cuda", enabled=use_amp)

    print(f"\n=== {phase_name} | epochs={epochs} | trainable={count_trainable_params(model):.1f}M ===")

    best_val_acc = 0.0
    patience = 0
    patience_limit = train_cfg.get("early_stopping_patience", 4)
    history = []
    global_step = start_global_step

    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss, train_acc, global_step = run_train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scheduler,
            device,
            scaler if use_amp else None,
            mixup_fn if phase_name == "phase2" else None,
            grad_accum,
            train_cfg.get("max_grad_norm", 1.0),
            global_step,
            ema,
        )

        val_loss, val_acc = run_eval_with_ema(model, ema, val_loader, device, use_amp, use_tta)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        elapsed = time.time() - start
        lr_now = optimizer.param_groups[0]["lr"]
        record = {
            "phase": phase_name,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": lr_now,
        }
        history.append(record)
        print(
            f"[{phase_name}] Epoch {epoch}/{epochs} ({elapsed/60:.1f}m) | "
            f"lr {lr_now:.2e} | val acc {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience = 0
            save_checkpoint(out_dir / "best_model.pt", model, index, data_cfg, model_cfg, val_acc, ema)
            print(f"  -> best saved (val acc {val_acc:.4f})")
        else:
            patience += 1
            if patience >= patience_limit:
                print("  Early stopping.")
                break

    return history, best_val_acc, global_step


def main():
    parser = argparse.ArgumentParser(description="WikiArt 최고 정확도 학습")
    parser.add_argument("--config", default="training/config_best.yaml")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    cfg = load_config(config_path)

    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    out_dir = PROJECT_ROOT / cfg["output"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = train_cfg.get("amp", True) and device.type == "cuda"
    use_tta = train_cfg.get("tta", {}).get("enabled", True)
    use_timm_tf = data_cfg.get("use_timm_transforms", True)

    print("=" * 60)
    print("WikiArt Best Accuracy Training")
    print("=" * 60)
    print(f"Model : {model_cfg['name']}")
    print(f"Size  : {data_cfg['image_size']}x{data_cfg['image_size']}")
    eval_bs = train_cfg.get("eval_batch_size", train_cfg["batch_size"])
    print(
        f"Batch : train {train_cfg['batch_size']} x accum {train_cfg.get('gradient_accumulation_steps', 1)}"
        f" | eval {eval_bs}"
    )
    if device.type == "cuda":
        print(f"GPU   : {torch.cuda.get_device_name(0)}")
    print("=" * 60)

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
    print(f"Classes: {num_classes} | Samples: {len(index.samples):,}")

    train_samples, val_samples, test_samples = split_samples(
        index,
        data_cfg.get("val_ratio", 0.15),
        data_cfg.get("test_ratio", 0.05),
        data_cfg.get("random_seed", 42),
    )

    train_tf = build_transforms(data_cfg["image_size"], cfg.get("augmentation", {}), True, use_timm_tf)
    eval_tf = build_transforms(data_cfg["image_size"], cfg.get("augmentation", {}), False, use_timm_tf)

    train_ds = WikiArtDataset(train_samples, index.class_to_idx, train_tf)
    val_ds = WikiArtDataset(val_samples, index.class_to_idx, eval_tf)
    test_ds = WikiArtDataset(test_samples, index.class_to_idx, eval_tf)

    train_loader_kwargs = {
        "batch_size": train_cfg["batch_size"],
        "num_workers": train_cfg.get("num_workers", 4),
        "pin_memory": train_cfg.get("pin_memory", device.type == "cuda"),
    }
    if train_cfg.get("persistent_workers") and train_loader_kwargs["num_workers"] > 0:
        train_loader_kwargs["persistent_workers"] = True

    eval_batch_size = train_cfg.get("eval_batch_size", train_cfg["batch_size"])
    eval_loader_kwargs = {
        "batch_size": eval_batch_size,
        "num_workers": train_cfg.get("num_workers", 4),
        "pin_memory": train_cfg.get("pin_memory", device.type == "cuda"),
    }

    sampler = make_weighted_sampler(train_samples, index.class_to_idx) if train_cfg.get("use_weighted_sampler", True) else None
    train_loader = DataLoader(train_ds, shuffle=sampler is None, sampler=sampler, **train_loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **eval_loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **eval_loader_kwargs)

    model = build_model(num_classes, model_cfg).to(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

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

    ema_cfg = train_cfg.get("ema", {})
    ema = (
        ModelEMA(
            model,
            decay=ema_cfg.get("decay", 0.9998),
            device=device,
            use_cpu=ema_cfg.get("on_cpu", False),
        )
        if ema_cfg.get("enabled", True)
        else None
    )
    if ema is not None and ema.use_cpu:
        print("EMA   : CPU (VRAM 절약)")
    mixup_fn = build_mixup_fn(num_classes, train_cfg.get("mixup", {}))

    all_history = []
    global_step = 0

    if train_cfg.get("two_phase", True):
        freeze_backbone(model)
        hist1, _, global_step = train_phase(
            "phase1",
            train_cfg.get("phase1_epochs", 2),
            model,
            train_loader,
            val_loader,
            index,
            data_cfg,
            model_cfg,
            train_cfg,
            device,
            out_dir,
            ema,
            None,
            use_amp,
            use_tta,
            global_step,
        )
        all_history.extend(hist1)

        if device.type == "cuda":
            torch.cuda.empty_cache()
        unfreeze_all(model)
        hist2, best_val, global_step = train_phase(
            "phase2",
            train_cfg.get("phase2_epochs", 10),
            model,
            train_loader,
            val_loader,
            index,
            data_cfg,
            model_cfg,
            train_cfg,
            device,
            out_dir,
            ema,
            mixup_fn,
            use_amp,
            use_tta,
            global_step,
        )
        all_history.extend(hist2)
    else:
        hist, best_val, _ = train_phase(
            "full",
            train_cfg.get("phase2_epochs", 12),
            model,
            train_loader,
            val_loader,
            index,
            data_cfg,
            model_cfg,
            train_cfg,
            device,
            out_dir,
            ema,
            mixup_fn,
            use_amp,
            use_tta,
        )
        all_history.extend(hist)

    with (out_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(all_history, f, indent=2)

    ckpt = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if ema is not None:
        del ema
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _, test_acc = run_eval_epoch(model, test_loader, device, use_amp, use_tta)
    print(f"\nTest accuracy (TTA): {test_acc:.4f}")

    summary = {
        "best_val_acc": ckpt.get("val_acc"),
        "test_acc": test_acc,
        "num_classes": num_classes,
        "config": str(config_path.name),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Done. Model: {out_dir / 'best_model.pt'}")
    print("Web .env:")
    print(f"  MODEL_CHECKPOINT={cfg['output']['dir']}/best_model.pt")
    print(f"  LABEL_MAP={cfg['output']['dir']}/label_map.json")


if __name__ == "__main__":
    main()
