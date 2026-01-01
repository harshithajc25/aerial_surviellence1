import os
import random
import shutil

# --- Configuration ---
image_dir = r"C:\Users\harsh\OneDrive\Documents\miniproject\boat\images"
annot_dir = r"C:\Users\harsh\OneDrive\Documents\miniproject\boat\annotations"
output_dir = r"C:\Users\harsh\OneDrive\Documents\miniproject\boat\boat_dataset_split"

split_ratio = [0.7, 0.2, 0.1]  # train, val, test
random.seed(42)

# --- Make output directories ---
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(output_dir, "images", split), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "annotations", split), exist_ok=True)

# --- Get all image files ---
images = [f for f in os.listdir(image_dir) if f.endswith(".jpg") or f.endswith(".png")]
random.shuffle(images)

# --- Split dataset ---
n_total = len(images)
n_train = int(n_total * split_ratio[0])
n_val = int(n_total * split_ratio[1])

train_files = images[:n_train]
val_files = images[n_train:n_train + n_val]
test_files = images[n_train + n_val:]

def copy_split(files, split):
    for f in files:
        img_src = os.path.join(image_dir, f)
        xml_src = os.path.join(annot_dir, f.replace(".jpg", ".xml").replace(".png", ".xml"))
        if os.path.exists(img_src) and os.path.exists(xml_src):
            shutil.copy(img_src, os.path.join(output_dir, "images", split, f))
            shutil.copy(xml_src, os.path.join(output_dir, "annotations", split, f.replace(".jpg", ".xml").replace(".png", ".xml")))

copy_split(train_files, "train")
copy_split(val_files, "val")
copy_split(test_files, "test")

print(f"✅ Split complete!")
print(f"Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")
