import os
import torch
import torch.nn as nn
import timm
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import glob

# ------------- Setup paths -------------
dataset_path = "/home/anna_rojesh/RetinAI/dataset"
val_csv_path = os.path.join(dataset_path, "valid.csv")
val_img_dir = os.path.join(dataset_path, "val_images_processed")
model_path = os.path.join(dataset_path, "best_retinai_model.pth")

# ------------- Device setup -------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------- SwinCORAL model -------------
class SwinCORAL(nn.Module):
    def __init__(self, num_classes=5):
        super(SwinCORAL, self).__init__()
        self.backbone = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=0)
        self.feature_dim = self.backbone.num_features if hasattr(self.backbone, "num_features") else 768
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.dropout = nn.Dropout(p=0.1)
        self.fc = nn.Linear(self.feature_dim, num_classes - 1)

    def forward(self, x):
        features = self.backbone(x)
        if features.dim() == 4:
            features = self.pool(features)
            features = features.view(features.size(0), -1)
        features = self.dropout(features)
        logits = self.fc(features)
        return logits

# ------------- Image path finder -------------
def find_image_path(img_id, img_dir):
    for dr_grade in ["0", "1", "2", "3", "4"]:
        path_pattern = os.path.join(img_dir, dr_grade, f"{img_id}.*")
        matches = glob.glob(path_pattern)
        if matches:
            return matches[0]
    return None

# ------------- Dataset -------------
class RetinAIDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row["id_code"]
        label = int(row["diagnosis"])

        img_path = find_image_path(img_id, self.img_dir)
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

# ------------- Transforms -------------
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ------------- Load dataset & model -------------
val_dataset = RetinAIDataset(val_csv_path, val_img_dir, transform=val_transform)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

model = SwinCORAL(num_classes=5).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# ------------- Get predictions & labels -------------
true_labels = []
pred_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        outputs = model(images)
        preds = torch.sum(outputs > 0, dim=1)

        pred_labels.extend(preds.cpu().numpy())
        true_labels.extend(labels.numpy())

# ------------- Confusion Matrix -------------
cm = confusion_matrix(true_labels, pred_labels)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["0", "1", "2", "3", "4"])
plt.figure(figsize=(8,6))
disp.plot(cmap='Blues')
plt.title("Confusion Matrix")
plt.savefig(os.path.join(dataset_path, "confusion_matrix.png"))
plt.show()