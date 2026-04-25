import os
import shutil
import glob
from pathlib import Path

# Mapping PlantDoc class names (with underscores) to PlantVillage class names
PLANTDOC_TO_PLANTVILLAGE = {
    "Apple_Scab_Leaf": "Apple___Apple_scab",
    "Apple_leaf": "Apple___healthy",
    "Apple_rust_leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper_leaf_spot": "Pepper,_bell___Bacterial_spot",
    "Bell_pepper_leaf": "Pepper,_bell___healthy",
    "Blueberry_leaf": "Blueberry___healthy",
    "Cherry_leaf": "Cherry_(including_sour)___healthy",
    "Corn_Gray_leaf_spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_leaf_blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_rust_leaf": "Corn_(maize)___Common_rust_",
    "Peach_leaf": "Peach___healthy",
    "Potato_leaf_early_blight": "Potato___Early_blight",
    "Potato_leaf_late_blight": "Potato___Late_blight",
    "Raspberry_leaf": "Raspberry___healthy",
    "Soyabean_leaf": "Soybean___healthy",
    "Squash_Powdery_mildew_leaf": "Squash___Powdery_mildew",
    "Strawberry_leaf": "Strawberry___healthy",
    "Tomato_Early_blight_leaf": "Tomato___Early_blight",
    "Tomato_Septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
    "Tomato_leaf": "Tomato___healthy",
    "Tomato_leaf_bacterial_spot": "Tomato___Bacterial_spot",
    "Tomato_leaf_late_blight": "Tomato___Late_blight",
    "Tomato_leaf_mosaic_virus": "Tomato___Tomato_mosaic_virus",
    "Tomato_leaf_yellow_virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato_mold_leaf": "Tomato___Leaf_Mold",
    "grape_leaf": "Grape___healthy",
    "grape_leaf_black_rot": "Grape___Black_rot",
    "Tomato_two_spotted_spider_mites_leaf": "Tomato___Spider_mites Two-spotted_spider_mite"
}

def merge_datasets(plantdoc_dir: str, target_dir: str):
    """
    Merges downloaded PlantDoc dataset into the PlantVillage dataset format.
    plantdoc_dir: Path to the extracted PlantDoc dataset (should contain 'train' and 'test' folders)
    target_dir: Path to the existing 'data' folder (e.g. 'data')
    """
    plantdoc_path = Path(plantdoc_dir)
    target_path = Path(target_dir)
    
    if not plantdoc_path.exists():
        print(f"Error: Could not find PlantDoc directory at {plantdoc_dir}")
        return
        
    print(f"Merging PlantDoc from {plantdoc_dir} into {target_dir}...")
    
    copied = 0
    skipped = 0
    
    # Process both train and test (we merge PlantDoc 'test' into our 'val' or 'train')
    for split in ['train', 'test']:
        split_dir = plantdoc_path / split
        if not split_dir.exists():
            continue
            
        target_split = 'train' if split == 'train' else 'val'
        
        for pd_class in os.listdir(split_dir):
            if pd_class not in PLANTDOC_TO_PLANTVILLAGE:
                print(f"Skipping unknown PlantDoc class: {pd_class}")
                continue
                
            pv_class = PLANTDOC_TO_PLANTVILLAGE[pd_class]
            target_class_dir = target_path / target_split / pv_class
            target_class_dir.mkdir(parents=True, exist_ok=True)
            
            # Copy images
            source_class_dir = split_dir / pd_class
            images = glob.glob(str(source_class_dir / "*.*"))
            
            for img in images:
                filename = os.path.basename(img)
                target_img = target_class_dir / f"plantdoc_{filename}"
                
                if not target_img.exists():
                    shutil.copy2(img, target_img)
                    copied += 1
                else:
                    skipped += 1
                    
    print("\nMerge Complete!")
    print(f"Successfully copied {copied} real-world images into the dataset.")
    print(f"Skipped {skipped} duplicates.")
    print("\nYou can now zip your 'data' folder and upload it to Google Colab for training!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Merge PlantDoc dataset into PlantVillage")
    parser.add_argument("--plantdoc", type=str, required=True, help="Path to extracted PlantDoc dataset")
    parser.add_argument("--data", type=str, default="data", help="Path to your existing data folder")
    
    args = parser.parse_args()
    merge_datasets(args.plantdoc, args.data)
