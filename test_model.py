import torch
import torchvision.transforms as transforms
from PIL import Image
import timm
import os

# ----------- 📌 Model Definition -----------
class SwinCORAL(torch.nn.Module):
    def __init__(self, num_classes=5):
        super(SwinCORAL, self).__init__()
        self.num_classes = num_classes
        self.backbone = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=0)
        self.feature_dim = self.backbone.num_features if hasattr(self.backbone, "num_features") else 768
        self.pool = torch.nn.AdaptiveAvgPool2d((1,1))
        self.dropout = torch.nn.Dropout(p=0.3)
        self.fc = torch.nn.Linear(self.feature_dim, num_classes - 1)  # CORAL Head

    def forward(self, x):
        features = self.backbone(x)
        if features.dim() == 4:
            features = self.pool(features)
            features = features.view(features.size(0), -1)
        features = self.dropout(features)
        logits = self.fc(features)
        return logits

# ----------- 📌 Load Model -----------
model_path = "/home/anna_rojesh/RetinAI/dataset/best_retinai_model.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SwinCORAL(num_classes=5).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# ----------- 📌 Preprocessing -----------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ----------- 📌 Load Test Image -----------
image_path = "/home/anna_rojesh/RetinAI/dataset/test_images_processed/4/fdd534271f3d.png"  # Change this!
image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

# ----------- 📌 Prediction -----------
with torch.no_grad():
    logits = model(image)
    prediction = (torch.sigmoid(logits) > 0.5).sum(dim=1).item()

# ----------- 📌 Output Result -----------
print(f"Predicted Diabetic Retinopathy Stage: {prediction}")