import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# Define dataset paths
base_path = "/home/anna_rojesh/RetinAI/dataset/"
folders = ["train_images", "val_images", "test_images"]
csv_files = ["train_1.csv", "valid.csv", "test.csv"]
output_size = (224, 224)  # Resize images to 224x224

# Function to preprocess and save images
def preprocess_images(folder):
    input_path = os.path.join(base_path, folder)
    output_path = os.path.join(base_path, f"{folder}_processed")

    if not os.path.exists(output_path):
        os.makedirs(output_path)

    for img_name in tqdm(os.listdir(input_path)):
        img_path = os.path.join(input_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue  # Skip corrupted images

        img = cv2.resize(img, output_size)  # Resize
        img = img / 255.0  # Normalize to [0,1]

        save_path = os.path.join(output_path, img_name)
        cv2.imwrite(save_path, (img * 255).astype(np.uint8))  # Save as uint8

    print(f"Processed images saved in {output_path}")

# Process each dataset folder
for folder in folders:
    preprocess_images(folder)