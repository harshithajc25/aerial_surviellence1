import os
import sys

def find_forest_dataset():
    # Common possible locations to check
    possible_locations = [
        os.path.expanduser("~"),
        os.path.expanduser("~/Downloads"),
        os.path.expanduser("~/Documents"),
        os.path.expanduser("~/Desktop"),
    ]
    
    print("Searching for the forest dataset...")
    
    for root, dirs, files in os.walk(os.path.expanduser("~")):
        # Skip system and hidden directories
        if any(skip in root for skip in ['AppData', 'Application Data', 'Local Settings', 'Windows']):
            continue
            
        # Look for directories that might contain the dataset
        if any(term in root.lower() for term in ['forest', 'segmentation', 'augment']):
            print(f"\nFound potential dataset location:")
            print(f"  {root}")
            print("\nContents:")
            try:
                # Show first few files in the directory
                for i, f in enumerate(os.listdir(root)[:5]):
                    print(f"  - {f}")
                if len(os.listdir(root)) > 5:
                    print(f"  - ... and {len(os.listdir(root)) - 5} more")
                print("\nIs this your dataset? (y/n): ")
                response = input().strip().lower()
                if response == 'y':
                    return root
            except Exception as e:
                print(f"  (Error reading directory: {e})")
                continue
    
    print("\nCould not automatically find the dataset.")
    print("Please enter the full path to your dataset directory:")
    return input().strip('"')  # Remove quotes if user pastes a path with them

if __name__ == "__main__":
    dataset_path = find_forest_dataset()
    print(f"\nDataset path to use: {dataset_path}")
    
    # Update the organize script with the correct path
    try:
        with open('organize_dataset.py', 'r') as f:
            content = f.read()
        
        # Update the source directory in the script
        new_content = content.replace(
            'source_dir = r"C:\\Users\\harsh\\Downloads\\augmented-forest-segmentation"',
            f'source_dir = r"{dataset_path}"',
            1  # Only replace the first occurrence
        )
        
        with open('organize_dataset.py', 'w') as f:
            f.write(new_content)
            
        print("\n✅ Updated organize_dataset.py with the correct path!")
        print("You can now run: python organize_dataset.py")
        
    except Exception as e:
        print(f"\n❌ Error updating the script: {e}")
        print("Please manually update the 'source_dir' in organize_dataset.py")
        print(f"with this path: {dataset_path}")
