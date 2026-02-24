from django.shortcuts import render
from django.core.files.storage import default_storage
import os
import torch
from PIL import Image
import torchvision.transforms as transforms
from django.conf import settings

# Load the trained model
model_path = os.path.join(settings.BASE_DIR, "best_retinai_model.pth")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define the model class structure (must match training)
class SwinCORAL(torch.nn.Module):
    def __init__(self, num_classes=5):
        super(SwinCORAL, self).__init__()
        import timm
        self.backbone = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=0)
        self.feature_dim = self.backbone.num_features if hasattr(self.backbone, "num_features") else 768
        self.fc = torch.nn.Linear(self.feature_dim, num_classes - 1)

    def forward(self, x):
        features = self.backbone(x)
        logits = self.fc(features)
        return logits

# Load the model
model = SwinCORAL(num_classes=5).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# Define image transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Homepage view
def home(request):
    return render(request, "home.html")

# Define stage mapping
STAGE_MAPPING = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR"
}

# Upload image and make prediction
def upload_image(request):
    if request.method == "POST" and request.FILES.get("image"):
        image_file = request.FILES["image"]
        file_path = default_storage.save("uploads/" + image_file.name, image_file)
        abs_path = os.path.join(settings.MEDIA_ROOT, file_path)

        # Load and preprocess the image
        image = Image.open(abs_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)

        # Make prediction
        with torch.no_grad():
            logits = model(image)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            stage = int(sum(probs > 0.5))  # Get predicted stage
            confidence = round(probs[stage - 1] * 100, 2) if stage > 0 else round((1 - probs[0]) * 100, 2)

        # Get readable stage label
        stage_label = STAGE_MAPPING.get(stage, "Unknown")

        # Get uploaded file URL
        uploaded_file_url = default_storage.url(file_path)

        # Render result with image + prediction
        return render(request, "result.html", {
            "stage": stage,
            "stage_label": stage_label,
            "confidence": confidence,
            "uploaded_file_url": uploaded_file_url,
        })

    return render(request, "home.html")
