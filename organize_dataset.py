import os
import shutil
from tqdm import tqdm

# Source directory
source_dir = r"C:\Users\harsh\Downloads\boat_dataset\Forest Segmented"

# Destination directory
dest_dir = r"data/boat"

def organize_dataset():
    print(f"Source: {source_dir}")
    print(f"Destination: {os.path.abspath(dest_dir)}\n")
    
    # Create necessary directories
    os.makedirs(os.path.join(dest_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(dest_dir, "masks"), exist_ok=True)
    
    # Get all files in the source directory
    all_files = []
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            all_files.append(os.path.join(root, file))
    
    # Filter for image files
    image_extensions = ('.jpg', '.jpeg', '.png', '.tif', '.tiff')
    image_files = [f for f in all_files if f.lower().endswith(image_extensions)]
    
    print(f"Found {len(image_files)} image files")
    
    # Counters
    copied = 0
    skipped = 0
    
    # Process each file
    for img_path in tqdm(image_files, desc="Organizing dataset"):
        try:
            # Get just the filename
            filename = os.path.basename(img_path)
            
            # Check if it's a mask (assuming masks have 'mask' in the filename)
            if 'mask' in filename.lower():
                dst_path = os.path.join(dest_dir, "masks", filename)
            else:
                dst_path = os.path.join(dest_dir, "images", filename)
            
            # Skip if file already exists
            if os.path.exists(dst_path):
                skipped += 1
                continue
                
            # Copy the file
            shutil.copy2(img_path, dst_path)
            copied += 1
            
        except Exception as e:
            print(f"\nError processing {img_path}: {str(e)}")
            continue
    
    print(f"\n✅ Organization complete!")
    print(f"Copied {copied} files")
    print(f"Skipped {skipped} existing files")
    print(f"\nImages: {os.path.abspath(os.path.join(dest_dir, 'images'))}")
    print(f"Masks:  {os.path.abspath(os.path.join(dest_dir, 'masks'))}")
    
    print(f"\n✅ Dataset organization complete!")
    print(f"Images saved to: {os.path.join(dest_dir, 'images')}")
    print(f"Masks saved to:  {os.path.join(dest_dir, 'masks')}")
    print(f"\nTotal images: {len(os.listdir(os.path.join(dest_dir, 'images')))}")
    print(f"Total masks:  {len(os.listdir(os.path.join(dest_dir, 'masks')))}")

if __name__ == "__main__":
    print("Starting dataset organization...")
    print(f"Source: {source_dir}")
    print(f"Destination: {os.path.abspath(dest_dir)}\n")
    
    organize_dataset()
