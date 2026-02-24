import os
import shutil
import pandas as pd

# Define dataset paths
datasets = {
    "train": {
        "img_dir": "/home/anna_rojesh/RetinAI/dataset/train_images_processed",
        "csv_path": "/home/anna_rojesh/RetinAI/dataset/train_1.csv"
    },
    "val": {
        "img_dir": "/home/anna_rojesh/RetinAI/dataset/val_images_processed",
        "csv_path": "/home/anna_rojesh/RetinAI/dataset/valid.csv"
    },
    "test": {
        "img_dir": "/home/anna_rojesh/RetinAI/dataset/test_images_processed",
        "csv_path": "/home/anna_rojesh/RetinAI/dataset/test.csv"
    }
}

# Column names in CSVs
image_column = "id_code"  # Change if different
label_column = "diagnosis"  # Change if different

# Process each dataset
for dataset, paths in datasets.items():
    img_dir = paths["img_dir"]
    csv_path = paths["csv_path"]

    if not os.path.exists(csv_path):
        print(f"⚠️ CSV file {csv_path} not found, skipping...")
        continue

    df = pd.read_csv(csv_path)

    # Move images to corresponding folders
    for _, row in df.iterrows():
        image_name = f"{row[image_column]}.png"  # Construct full image filename
        label = str(row[label_column])  # Get label (0,1,2,3,4)

        src_path = os.path.join(img_dir, image_name)
        dst_path = os.path.join(img_dir, label, image_name)

        if os.path.exists(src_path):  # Move only if the file exists
            shutil.move(src_path, dst_path)
        else:
            print(f"⚠️ Warning: {src_path} not found!")

    print(f"✅ {dataset.capitalize()} images moved into subfolders successfully!")

print("🎯 All preprocessed datasets organized!")