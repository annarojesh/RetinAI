import torch
import torch.nn as nn
import torchvision.transforms as transforms
import timm
import argparse
from PIL import Image
import os

# ----------- 📌 Define Model (Must Match Training) -----------
class SwinCORAL(nn.Module):
    def __init__(self, num_classes=5):  # ✅ Ensure num_classes=5 (Matches Training)
        super(SwinCORAL, self).__init__()
        self.num_classes = num_classes
        self.backbone = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=0)
        self.feature_dim = self.backbone.num_features
        self.fc = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        logits = self.fc(features)
        return logits

# ----------- 📌 Load Model -----------
def load_model(model_path, device):
    model = SwinCORAL(num_classes=5).to(device)  # ✅ Ensure num_classes=5
    state_dict = torch.load(model_path, map_location=device)

    # ✅ Ensure strict=False to ignore any missing/unexpected keys
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model

# ----------- 📌 Preprocess Image -----------
def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)  # Add batch dimension

# ----------- 📌 Inference -----------
def predict(image_path, model, device):
    image_tensor = preprocess_image(image_path).to(device)

    with torch.no_grad():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()

    return logits, probabilities, predicted_class

# ----------- 📌 Main Execution -----------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RetinAI Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    args = parser.parse_args()

    # Use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("🚀 Using device:", device)

    # ✅ Define the correct model path (update if needed)
    model_path = "/home/anna_rojesh/RetinAI/dataset/best_retinai_model.pth"

    # ✅ Ensure model file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Model file not found: {model_path}")

    # ✅ Ensure image file exists
    if not os.path.exists(args.image):
        raise FileNotFoundError(f"❌ Image file not found: {args.image}")

    # ✅ Load Model
    print("✅ Model loaded successfully!")
    model = load_model(model_path, device)

    # ✅ Run Prediction
    logits, probabilities, predicted_class = predict(args.image, model, device)

    # ✅ Print Results
    print("📊 Logits:", logits)
    print("📊 Probabilities:", probabilities)
    print("🔍 Predicted DR Stage:", predicted_class)
