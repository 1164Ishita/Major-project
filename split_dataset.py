# split_dataset_combined.py

import os
import random
import shutil

# -----------------------------
# Paths
# -----------------------------
TRAIN_DIR = "data/train"          # original train folder
VAL_DIR = "data/validation"       # original validation folder
OUTPUT_DIR = "data_split"         # folder where the new split will be created

# Split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Seed for reproducibility
random.seed(42)

# -----------------------------
# Prepare output folders
# -----------------------------
for split in ["train", "validation", "test"]:
    os.makedirs(os.path.join(OUTPUT_DIR, split), exist_ok=True)

# -----------------------------
# Process each class
# -----------------------------
classes = os.listdir(TRAIN_DIR)  # assuming same class names in VAL_DIR

for class_name in classes:
    # Collect all images from train + validation
    images = []

    # Add train images
    train_class_path = os.path.join(TRAIN_DIR, class_name)
    if os.path.exists(train_class_path):
        images += [os.path.join(train_class_path, f) 
                   for f in os.listdir(train_class_path)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    # Add validation images
    val_class_path = os.path.join(VAL_DIR, class_name)
    if os.path.exists(val_class_path):
        images += [os.path.join(val_class_path, f) 
                   for f in os.listdir(val_class_path)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    # Shuffle all images
    random.shuffle(images)

    n_total = len(images)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)
    n_test = n_total - n_train - n_val

    # Create class folders inside each split
    for split in ["train", "validation", "test"]:
        os.makedirs(os.path.join(OUTPUT_DIR, split, class_name), exist_ok=True)

    # Copy images to appropriate split
    for i, img_path in enumerate(images):
        img_name = os.path.basename(img_path)
        if i < n_train:
            dst = os.path.join(OUTPUT_DIR, "train", class_name, img_name)
        elif i < n_train + n_val:
            dst = os.path.join(OUTPUT_DIR, "validation", class_name, img_name)
        else:
            dst = os.path.join(OUTPUT_DIR, "test", class_name, img_name)
        shutil.copy2(img_path, dst)

print("✅ Dataset combined and split successfully!")
