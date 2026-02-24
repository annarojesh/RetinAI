import os
import pandas as pd

# Define paths
BALANCED_TRAIN_DIR = "dataset/balanced_train"
BALANCED_TRAIN_CSV = "dataset/balanced_train.csv"

# Collect image paths and labels
data = []
for label in sorted(os.listdir(BALANCED_TRAIN_DIR)):  # Sort to maintain order
    class_dir = os.path.join(BALANCED_TRAIN_DIR, label)
    if os.path.isdir(class_dir):  # Ensure it's a directory
        for img_file in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_file)
            data.append([img_path, label])

# Create DataFrame and save as CSV
df = pd.DataFrame(data, columns=["image_path", "diagnosis"])
df.to_csv(BALANCED_TRAIN_CSV, index=False)

print(f"✅ Created {BALANCED_TRAIN_CSV} with {len(df)} entries.")
