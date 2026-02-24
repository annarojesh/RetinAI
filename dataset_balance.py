import os
import pandas as pd
import shutil
from tqdm import tqdm
import imgaug.augmenters as iaa
import cv2

# Define paths
DATASET_DIR = "dataset"
TRAIN_CSV = os.path.join(DATASET_DIR, "train_1.csv")
BALANCED_TRAIN_DIR = os.path.join(DATASET_DIR, "balanced_train")
BALANCED_TRAIN_CSV = os.path.join(DATASET_DIR, "balanced_train.csv")

# Ensure output directory exists
os.makedirs(BALANCED_TRAIN_DIR, exist_ok=True)

# Load dataset CSV
df = pd.read_csv(TRAIN_CSV)

# Print original class distribution
print("Original Class Distribution:\n", df["diagnosis"].value_counts())

# Define augmentation sequence
augmenter = iaa.Sequential([
    iaa.Fliplr(0.5),  # Horizontal Flip
    iaa.Affine(rotate=(-20, 20)),  # Rotate
    iaa.GaussianBlur(sigma=(0.0, 1.0))  # Blur
])

# Find max class count for balancing
max_count = df["diagnosis"].value_counts().max()

# Store new dataset info
balanced_data = []

# Balance each class
for class_label, group in df.groupby("diagnosis"):
    class_dir = os.path.join(BALANCED_TRAIN_DIR, str(class_label))
    os.makedirs(class_dir, exist_ok=True)

    # Copy existing images
    for _, row in group.iterrows():
        src_path = os.path.join(DATASET_DIR, "train_images_processed", row["id_code"] + ".png")
        dst_path = os.path.join(class_dir, row["id_code"] + ".png")
        if os.path.exists(src_path):
            shutil.copy(src_path, dst_path)
            balanced_data.append([dst_path, class_label])

    # Augment images if needed
    num_to_generate = max_count - len(group)
    print(f"Augmenting {num_to_generate} images for class {class_label}...")

    for i in tqdm(range(num_to_generate)):
        sample_row = group.sample(n=1).iloc[0]
        src_img_path = os.path.join(DATASET_DIR, "train_images_processed", sample_row["id_code"] + ".png")

        if os.path.exists(src_img_path):
            img = cv2.imread(src_img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            augmented_img = augmenter(image=img)

            new_filename = f"{sample_row['id_code']}_aug_{i}.png"
            new_img_path = os.path.join(class_dir, new_filename)

            cv2.imwrite(new_img_path, cv2.cvtColor(augmented_img, cv2.COLOR_RGB2BGR))
            balanced_data.append([new_img_path, class_label])

# Save new dataset CSV
balanced_df = pd.DataFrame(balanced_data, columns=["image_path", "diagnosis"])
balanced_df.to_csv(BALANCED_TRAIN_CSV, index=False)

print("✅ Dataset balancing complete! CSV saved as:", BALANCED_TRAIN_CSV)
