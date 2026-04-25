"""
LeafGuard AI — Model Evaluation
Comprehensive evaluation with metrics, confusion matrix, and per-class analysis.
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.cuda.amp import autocast
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix, roc_auc_score
)
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent))

from model import build_model
from dataset import create_dataloaders
from classes import NUM_CLASSES, DISEASE_CLASSES


def evaluate(args):
    """Run comprehensive model evaluation."""
    print("=" * 60)
    print("  LeafGuard AI — Model Evaluation")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    # Load model
    model = build_model(num_classes=NUM_CLASSES, backbone=args.backbone, pretrained=False)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"[Model] Loaded checkpoint: epoch {checkpoint.get('epoch', '?')}")

    # Load data
    _, val_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        use_weighted_sampler=False,
    )

    # ── Inference ────────────────────────────────────────────
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for images, targets in tqdm(val_loader, desc="Evaluating"):
            images = images.to(device, non_blocking=True)
            with autocast():
                outputs = model(images)
            
            probs = outputs["probabilities"].cpu().numpy()
            preds = probs.argmax(axis=1)
            
            all_preds.extend(preds)
            all_targets.extend(targets.numpy())
            all_probs.extend(probs)

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)

    # ── Metrics ──────────────────────────────────────────────
    class_names = [DISEASE_CLASSES[i]["name"] for i in range(NUM_CLASSES)]

    metrics = {
        "accuracy": float(accuracy_score(all_targets, all_preds)),
        "macro_f1": float(f1_score(all_targets, all_preds, average="macro")),
        "weighted_f1": float(f1_score(all_targets, all_preds, average="weighted")),
        "macro_precision": float(precision_score(all_targets, all_preds, average="macro")),
        "macro_recall": float(recall_score(all_targets, all_preds, average="macro")),
    }

    # Top-5 accuracy
    top5_correct = 0
    for i, target in enumerate(all_targets):
        top5_idxs = np.argsort(all_probs[i])[::-1][:5]
        if target in top5_idxs:
            top5_correct += 1
    metrics["top5_accuracy"] = top5_correct / len(all_targets)

    # AUC-ROC (One-vs-Rest)
    try:
        metrics["auc_roc_ovr"] = float(roc_auc_score(
            all_targets, all_probs, multi_class="ovr", average="macro"
        ))
    except ValueError:
        metrics["auc_roc_ovr"] = None

    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:25s}: {v:.4f}" if v else f"  {k:25s}: N/A")

    # ── Classification Report ────────────────────────────────
    report = classification_report(all_targets, all_preds, target_names=class_names, digits=4)
    print(f"\n{report}")

    # ── Save Results ─────────────────────────────────────────
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Metrics JSON
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds)
    fig, ax = plt.subplots(figsize=(20, 18))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="YlGn",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, linewidths=0.5,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("LeafGuard AI — Confusion Matrix", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(fontsize=7)
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    print(f"\n[Output] Results saved to: {output_dir}")
    print(f"  - metrics.json")
    print(f"  - confusion_matrix.png")
    

def main():
    parser = argparse.ArgumentParser(description="LeafGuard AI Evaluation")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data-dir", type=str, default="data", help="Path to dataset")
    parser.add_argument("--backbone", type=str, default="tf_efficientnetv2_s")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
