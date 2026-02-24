import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import timm  
from torch.amp import GradScaler, autocast
import pandas as pd
from PIL import Image
import time, random
import glob
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

# Set dataset paths
dataset_path = "/home/anna_rojesh/RetinAI/dataset"
train_csv_path = os.path.join(dataset_path, "train_1.csv")
val_csv_path   = os.path.join(dataset_path, "valid.csv")
train_img_dir  = os.path.join(dataset_path, "train_images_processed")
val_img_dir    = os.path.join(dataset_path, "val_images_processed")

# Ensure reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

#  Image Path Helper Function
def find_image_path(img_id, img_dir):
    for dr_grade in ["0", "1", "2", "3", "4"]:
        path_pattern = os.path.join(img_dir, dr_grade, f"{img_id}.*")  # Matches any extension
        matches = glob.glob(path_pattern)
        if matches:
            return matches[0]  # Return first match
    return None

#  Custom Dataset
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
        if img_path is None:
            raise FileNotFoundError(f"Image {img_id} not found in {self.img_dir}")

        # Load and transform image
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        return image, label

# Data Transforms
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Use pin_memory only when GPU is available
pin_memory = True if torch.cuda.is_available() else False

# Create datasets & loaders
train_dataset = RetinAIDataset(train_csv_path, train_img_dir, transform=train_transform)
val_dataset   = RetinAIDataset(val_csv_path, val_img_dir, transform=val_transform)
train_loader  = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=pin_memory)
val_loader    = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4, pin_memory=pin_memory)

#  Model Definition
class SwinCORAL(nn.Module):
    def __init__(self, num_classes=5):
        super(SwinCORAL, self).__init__()
        self.num_classes = num_classes
        self.backbone = timm.create_model("swin_tiny_patch4_window7_224", pretrained=True, num_classes=0)
        self.feature_dim = self.backbone.num_features if hasattr(self.backbone, "num_features") else 768
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.dropout = nn.Dropout(p=0.1)  # Reduced dropout
        self.fc = nn.Linear(self.feature_dim, num_classes - 1)  # CORAL Head

    def forward(self, x):
        features = self.backbone(x)
        if features.dim() == 4:
            features = self.pool(features)
            features = features.view(features.size(0), -1)
        features = self.dropout(features)
        logits = self.fc(features)
        return logits

#  Loss Function
class FocalCORALLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalCORALLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, labels):
        batch_size, num_thresholds = logits.size()
        targets = torch.zeros((batch_size, num_thresholds), device=logits.device)
        for j in range(num_thresholds):
            targets[:, j] = (labels > j).float()
        probs = torch.sigmoid(logits)
        epsilon = 1e-6  # Prevent log(0) errors
        pos_loss = -self.alpha * (1 - probs) ** self.gamma * targets * torch.log(probs + epsilon)
        neg_loss = -(1 - self.alpha) * probs ** self.gamma * (1 - targets) * torch.log(1 - probs + epsilon)
        return (pos_loss + neg_loss).mean()

# Training Setup
model = SwinCORAL(num_classes=5).to(device)
criterion = FocalCORALLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
scaler = GradScaler()

#  Training Loop
num_epochs = 20
best_val_acc = 0.0
train_acc_history, val_acc_history = [], []

for epoch in range(num_epochs):
    model.train()
    correct_train, total_train = 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        with autocast(device_type="cuda"):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        predicted_labels = torch.sum(logits > 0, dim=1)
        correct_train += (predicted_labels == labels).sum().item()
        total_train += labels.size(0)

    train_acc = correct_train / total_train
    train_acc_history.append(train_acc)

    model.eval()
    correct_val, total_val = 0, 0
    true_labels, pred_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            predicted_labels = torch.sum(logits > 0, dim=1)

            correct_val += (predicted_labels == labels).sum().item()
            total_val += labels.size(0)

            true_labels.extend(labels.cpu().numpy())
            pred_labels.extend(predicted_labels.cpu().numpy())

    val_acc = correct_val / total_val
    val_acc_history.append(val_acc)
    scheduler.step()

    # Save best model
    if epoch == 0 or val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), os.path.join(dataset_path, "best_retinai_model.pth"))
        print(f" Model saved at epoch {epoch+1} with Val Acc = {val_acc:.4f}")

    print(f"Epoch {epoch+1}: Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}") 

print("Classification Report:\n", classification_report(true_labels, pred_labels))
