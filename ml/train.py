"""
LeafGuard AI — Training Pipeline
Full training loop with mixed precision, cosine annealing, and MLflow tracking.
"""

import os
import sys
import time
import argparse
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LinearLR, SequentialLR
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from tqdm import tqdm

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent))

from model import LeafGuardModel, MultiTaskLoss, build_model
from dataset import create_dataloaders, mixup_data, cutmix_data
from classes import NUM_CLASSES, DISEASE_CLASSES


def train_one_epoch(
    model: LeafGuardModel,
    loader: torch.utils.data.DataLoader,
    criterion: MultiTaskLoss,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    epoch: int,
    use_mixup: bool = True,
) -> Dict[str, float]:
    """Train for one epoch with mixed precision and MixUp/CutMix."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False)
    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # Apply MixUp or CutMix randomly
        mixed = False
        if use_mixup and np.random.rand() < 0.5:
            if np.random.rand() < 0.5:
                images, targets_a, targets_b, lam = mixup_data(images, targets)
            else:
                images, targets_a, targets_b, lam = cutmix_data(images, targets)
            mixed = True

        optimizer.zero_grad(set_to_none=True)

        with autocast():
            outputs = model(images)
            if mixed:
                loss_a = criterion(outputs["logits"], targets_a)
                loss_b = criterion(outputs["logits"], targets_b)
                loss_dict = {
                    "total_loss": lam * loss_a["total_loss"] + (1 - lam) * loss_b["total_loss"],
                    "cls_loss": lam * loss_a["cls_loss"] + (1 - lam) * loss_b["cls_loss"],
                }
            else:
                loss_dict = criterion(outputs["logits"], targets)

        scaler.scale(loss_dict["total_loss"]).backward()
        
        # Gradient clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        scaler.step(optimizer)
        scaler.update()

        # Metrics
        running_loss += loss_dict["total_loss"].item()
        preds = outputs["logits"].argmax(dim=1)
        if not mixed:
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

        pbar.set_postfix({
            "loss": f"{running_loss / (batch_idx + 1):.4f}",
            "acc": f"{correct / max(total, 1) * 100:.1f}%",
        })

    metrics = {
        "train_loss": running_loss / len(loader),
        "train_acc": correct / max(total, 1),
    }
    
    if all_preds:
        metrics["train_f1"] = f1_score(all_targets, all_preds, average="macro")
    
    return metrics


@torch.no_grad()
def validate(
    model: LeafGuardModel,
    loader: torch.utils.data.DataLoader,
    criterion: MultiTaskLoss,
    device: torch.device,
    epoch: int,
) -> Dict[str, float]:
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []

    pbar = tqdm(loader, desc=f"Epoch {epoch} [Val]  ", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with autocast():
            outputs = model(images)
            loss_dict = criterion(outputs["logits"], targets)

        running_loss += loss_dict["total_loss"].item()
        preds = outputs["logits"].argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())
        all_probs.extend(outputs["probabilities"].cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    metrics = {
        "val_loss": running_loss / len(loader),
        "val_acc": (all_preds == all_targets).mean(),
        "val_f1": f1_score(all_targets, all_preds, average="macro"),
    }

    return metrics


def train(args):
    """Main training function."""
    print("=" * 60)
    print("  LeafGuard AI — Training Pipeline")
    print("=" * 60)

    # ── Device Setup ─────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Data ─────────────────────────────────────────────────
    print(f"\n[Data] Loading from: {args.data_dir}")
    train_loader, val_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
    )

    # ── Model ────────────────────────────────────────────────
    print(f"\n[Model] Building: {args.backbone}")
    model = build_model(
        num_classes=NUM_CLASSES,
        backbone=args.backbone,
        pretrained=True,
    ).to(device)

    # ── Loss ─────────────────────────────────────────────────
    class_weights = train_loader.dataset.get_class_weights().to(device)
    criterion = MultiTaskLoss(class_weights=class_weights).to(device)

    # ── Optimizer ────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # ── Scheduler: Linear warmup → Cosine annealing ─────────
    warmup_scheduler = LinearLR(
        optimizer, start_factor=0.01, total_iters=args.warmup_epochs
    )
    cosine_scheduler = CosineAnnealingWarmRestarts(
        optimizer, T_0=args.epochs - args.warmup_epochs, T_mult=1
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[args.warmup_epochs],
    )

    # ── Mixed Precision ──────────────────────────────────────
    scaler = GradScaler()

    # ── Training Loop ────────────────────────────────────────
    best_f1 = 0.0
    patience_counter = 0
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Starting training for {args.epochs} epochs")
    print(f"  Batch size: {args.batch_size} | LR: {args.lr}")
    print(f"{'='*60}\n")

    for epoch in range(1, args.epochs + 1):
        t_start = time.time()

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler,
            device, epoch, use_mixup=args.use_mixup,
        )

        # Validate
        val_metrics = validate(model, val_loader, criterion, device, epoch)

        # Step scheduler
        scheduler.step()

        elapsed = time.time() - t_start
        lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Loss: {train_metrics['train_loss']:.4f}/{val_metrics['val_loss']:.4f} | "
            f"Acc: {train_metrics['train_acc']*100:.1f}%/{val_metrics['val_acc']*100:.1f}% | "
            f"F1: {val_metrics['val_f1']:.4f} | "
            f"LR: {lr:.2e} | "
            f"Time: {elapsed:.1f}s"
        )

        # ── Checkpoint on best F1 ────────────────────────────
        if val_metrics["val_f1"] > best_f1:
            best_f1 = val_metrics["val_f1"]
            patience_counter = 0
            
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_f1": best_f1,
                "val_acc": val_metrics["val_acc"],
                "args": vars(args),
            }
            torch.save(checkpoint, save_dir / "best_model.pt")
            print(f"  ✓ New best F1: {best_f1:.4f} — Model saved!")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n[Early Stopping] No improvement for {args.patience} epochs.")
                break

    print(f"\n{'='*60}")
    print(f"  Training Complete!")
    print(f"  Best Validation F1: {best_f1:.4f}")
    print(f"  Model saved to: {save_dir / 'best_model.pt'}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="LeafGuard AI Training")
    
    # Data
    parser.add_argument("--data-dir", type=str, default="data", help="Path to dataset")
    parser.add_argument("--img-size", type=int, default=224, help="Input image size")
    
    # Model
    parser.add_argument("--backbone", type=str, default="tf_efficientnetv2_s",
                        choices=["tf_efficientnetv2_s", "tf_efficientnetv2_m",
                                 "tf_efficientnetv2_l", "convnext_base"],
                        help="Backbone architecture")
    
    # Training
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="Warmup epochs")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--use-mixup", action="store_true", default=True, help="Use MixUp/CutMix")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    
    # Output
    parser.add_argument("--save-dir", type=str, default="checkpoints", help="Save directory")
    
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
