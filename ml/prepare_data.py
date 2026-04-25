"""
LeafGuard AI — Dataset Download & Preparation
Downloads PlantVillage dataset and splits into train/val/test.
"""

import os
import shutil
import argparse
from pathlib import Path
from typing import Tuple
import random

# Note: kagglehub or manual download required for the actual dataset
# This script handles splitting an already-downloaded dataset


def split_dataset(
    source_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
):
    """
    Split a folder-organized dataset into train/val/test splits.
    
    Expected source structure:
        source_dir/
        ├── Apple___Apple_scab/
        │   ├── image1.jpg
        │   └── ...
        ├── Apple___Black_rot/
        └── ...
    
    Output structure:
        output_dir/
        ├── train/
        │   ├── Apple___Apple_scab/
        │   └── ...
        ├── val/
        │   └── ...
        └── test/
            └── ...
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"
    
    random.seed(seed)
    source = Path(source_dir)
    output = Path(output_dir)
    
    print(f"[Dataset] Source: {source}")
    print(f"[Dataset] Output: {output}")
    print(f"[Dataset] Split: {train_ratio:.0%} / {val_ratio:.0%} / {test_ratio:.0%}")
    print()
    
    total_images = 0
    split_counts = {"train": 0, "val": 0, "test": 0}
    
    # Get all class directories
    class_dirs = sorted([d for d in source.iterdir() if d.is_dir()])
    print(f"[Dataset] Found {len(class_dirs)} classes")
    
    for cls_dir in class_dirs:
        cls_name = cls_dir.name
        
        # Get all images
        images = sorted([
            f for f in cls_dir.iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ])
        
        if not images:
            print(f"  ⚠ {cls_name}: no images found, skipping")
            continue
        
        # Shuffle
        random.shuffle(images)
        
        # Split
        n = len(images)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        
        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }
        
        for split_name, split_images in splits.items():
            dest_dir = output / split_name / cls_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            
            for img in split_images:
                shutil.copy2(img, dest_dir / img.name)
            
            split_counts[split_name] += len(split_images)
        
        total_images += n
        print(f"  ✓ {cls_name}: {n} images → "
              f"train={len(splits['train'])}, "
              f"val={len(splits['val'])}, "
              f"test={len(splits['test'])}")
    
    print(f"\n{'='*50}")
    print(f"[Dataset] Total: {total_images} images")
    for split, count in split_counts.items():
        print(f"  {split:6s}: {count:6d} images ({count/total_images*100:.1f}%)")
    print(f"[Dataset] Output saved to: {output}")


def download_plantvillage(output_dir: str = "data/raw"):
    """
    Instructions for downloading the PlantVillage dataset.
    """
    print("=" * 60)
    print("  PlantVillage Dataset Download Instructions")
    print("=" * 60)
    print()
    print("Option 1: Kaggle (recommended)")
    print("  1. Install kaggle CLI: pip install kaggle")
    print("  2. Set up API key: ~/.kaggle/kaggle.json")
    print("  3. Run:")
    print('     kaggle datasets download -d abdallahalidev/plantvillage-dataset')
    print(f'     unzip plantvillage-dataset.zip -d {output_dir}')
    print()
    print("Option 2: Direct download")
    print("  Visit: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset")
    print(f"  Extract to: {output_dir}/")
    print()
    print("Option 3: TensorFlow Datasets")
    print("  import tensorflow_datasets as tfds")
    print("  ds = tfds.load('plant_village', split='train')")
    print()
    print("After download, run:")
    print(f"  python prepare_data.py --source {output_dir}/plantvillage --output data")


def main():
    parser = argparse.ArgumentParser(description="LeafGuard AI Data Preparation")
    subparsers = parser.add_subparsers(dest="command")
    
    # Download
    dl_parser = subparsers.add_parser("download", help="Show download instructions")
    dl_parser.add_argument("--output", type=str, default="data/raw")
    
    # Split
    split_parser = subparsers.add_parser("split", help="Split dataset into train/val/test")
    split_parser.add_argument("--source", type=str, required=True, help="Source dataset directory")
    split_parser.add_argument("--output", type=str, default="data", help="Output directory")
    split_parser.add_argument("--train-ratio", type=float, default=0.8)
    split_parser.add_argument("--val-ratio", type=float, default=0.1)
    split_parser.add_argument("--test-ratio", type=float, default=0.1)
    split_parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    if args.command == "download":
        download_plantvillage(args.output)
    elif args.command == "split":
        split_dataset(
            args.source, args.output,
            args.train_ratio, args.val_ratio, args.test_ratio,
            args.seed,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
