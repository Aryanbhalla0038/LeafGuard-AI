"""
LeafGuard AI — Dataset & Data Loading
PlantVillage dataset loader with advanced augmentation pipeline.
"""

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ── Image Constants ──────────────────────────────────────────────
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


class PlantVillageDataset(Dataset):
    """
    PlantVillage dataset loader.
    
    Expects directory structure:
        data/
        ├── train/
        │   ├── Apple___Apple_scab/
        │   ├── Apple___Black_rot/
        │   └── ...
        └── val/
            ├── Apple___Apple_scab/
            └── ...
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        img_size: int = IMG_SIZE,
        augment: bool = True,
    ):
        self.root_dir = Path(root_dir) / split
        self.img_size = img_size
        self.augment = augment and (split == "train")
        
        # Build class-to-index mapping
        self.classes = sorted(
            d.name for d in self.root_dir.iterdir() if d.is_dir()
        )
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # Collect all image paths and labels
        self.samples = []
        for cls_name in self.classes:
            cls_dir = self.root_dir / cls_name
            for img_path in cls_dir.glob("*"):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    self.samples.append((str(img_path), self.class_to_idx[cls_name]))
        
        # Build transforms
        self.transform = self._build_transforms()
        
        print(f"[Dataset] Loaded {len(self.samples)} images, "
              f"{len(self.classes)} classes from {self.root_dir}")

    def _build_transforms(self) -> A.Compose:
        """Build albumentations augmentation pipeline."""
        if self.augment:
            return A.Compose([
                A.RandomResizedCrop(size=(self.img_size, self.img_size), scale=(0.7, 1.0)),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.RandomRotate90(p=0.3),
                A.ShiftScaleRotate(
                    shift_limit=0.1, scale_limit=0.2,
                    rotate_limit=30, p=0.5
                ),
                A.OneOf([
                    A.GaussNoise(std_range=(0.01, 0.05)),
                    A.GaussianBlur(blur_limit=(3, 7)),
                    A.MotionBlur(blur_limit=7),
                ], p=0.3),
                A.OneOf([
                    A.OpticalDistortion(distort_limit=0.05),
                    A.GridDistortion(num_steps=5, distort_limit=0.05),
                ], p=0.2),
                A.ColorJitter(
                    brightness=0.3, contrast=0.3,
                    saturation=0.3, hue=0.1, p=0.5
                ),
                A.CoarseDropout(
                    num_holes_range=(1, 8),
                    hole_height_range=(1, self.img_size // 8),
                    hole_width_range=(1, self.img_size // 8),
                    p=0.3
                ),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ])
        else:
            return A.Compose([
                A.Resize(height=self.img_size, width=self.img_size),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = np.array(Image.open(img_path).convert("RGB"))
        transformed = self.transform(image=image)
        return transformed["image"], label

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse frequency weights for class-imbalanced training."""
        counts = np.zeros(len(self.classes))
        for _, label in self.samples:
            counts[label] += 1
        weights = 1.0 / (counts + 1e-6)
        weights = weights / weights.sum() * len(self.classes)
        return torch.FloatTensor(weights)

    def get_sampler(self) -> WeightedRandomSampler:
        """Create a weighted random sampler for balanced training."""
        class_counts = np.zeros(len(self.classes))
        for _, label in self.samples:
            class_counts[label] += 1
        
        sample_weights = [1.0 / class_counts[label] for _, label in self.samples]
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(self.samples),
            replacement=True,
        )


def create_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    img_size: int = IMG_SIZE,
    num_workers: int = 4,
    use_weighted_sampler: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders."""
    
    train_dataset = PlantVillageDataset(data_dir, split="train", img_size=img_size, augment=True)
    val_dataset = PlantVillageDataset(data_dir, split="val", img_size=img_size, augment=False)
    
    train_sampler = train_dataset.get_sampler() if use_weighted_sampler else None
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(not use_weighted_sampler),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader


# ── MixUp / CutMix Augmentation ─────────────────────────────────

def mixup_data(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Apply MixUp augmentation."""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam


def cutmix_data(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Apply CutMix augmentation."""
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    
    _, _, H, W = x.shape
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    
    x1 = np.clip(cx - cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y2 = np.clip(cy + cut_h // 2, 0, H)
    
    x_clone = x.clone()
    x_clone[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
    
    lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))
    return x_clone, y, y[index], lam
