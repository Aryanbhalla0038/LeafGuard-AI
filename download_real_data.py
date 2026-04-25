import os
import urllib.request
import zipfile
import shutil
import sys
from pathlib import Path

# Fix path to import ml.prepare_data
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.prepare_data import split_dataset

DATA_DIR = Path("data/raw")
ZIP_URL = "https://github.com/spMohanty/PlantVillage-Dataset/archive/refs/heads/master.zip"
ZIP_PATH = DATA_DIR / "PlantVillage-Dataset.zip"
EXTRACTED_DIR = DATA_DIR / "PlantVillage-Dataset-master" / "raw" / "color"

def download_progress(count, block_size, total_size):
    downloaded = count * block_size
    if total_size > 0:
        percent = int(downloaded * 100 / total_size)
        sys.stdout.write(f"\\rDownloading Dataset: {percent}%")
    else:
        sys.stdout.write(f"\\rDownloading Dataset: {downloaded // (1024*1024)} MB")
    sys.stdout.flush()

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print(" LeafGuard AI - Dataset Downloader")
    print("=" * 60)

    # 1. Download
    if not ZIP_PATH.exists():
        print(f"\n[1/3] Downloading PlantVillage dataset (~1.8GB) from GitHub...")
        urllib.request.urlretrieve(ZIP_URL, ZIP_PATH, reporthook=download_progress)
        print("\nDownload complete!")
    else:
        print(f"\n[1/3] Zip file already exists at {ZIP_PATH}, skipping download.")

    # 2. Extract
    print("\n[2/3] Extracting dataset (this may take a minute)...")
    if not EXTRACTED_DIR.exists():
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)
        print("Extraction complete!")
    else:
        print("Dataset already extracted.")

    # 3. Split
    print("\n[3/3] Splitting dataset into train/val/test...")
    output_dir = "data"
    
    # Check if data/train already has folders
    train_dir = Path(output_dir) / "train"
    if train_dir.exists() and len(list(train_dir.iterdir())) > 0:
        print("Dataset is already split! Ready for training.")
        return

    split_dataset(
        source_dir=str(EXTRACTED_DIR),
        output_dir=output_dir,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=42
    )

    print("\n All done! You can now run the training script.")
    print("   Run: python ml/train.py --data-dir data")

if __name__ == "__main__":
    main()
