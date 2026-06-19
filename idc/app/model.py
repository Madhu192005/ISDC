import torch
import torch.nn as nn
import os
from torchvision import models, transforms
from PIL import Image
classes = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]
device = torch.device("cpu")
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 6)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pth")
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)
model.eval()
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])
def predict_image(image: Image.Image):
    image = image.convert("RGB")
    image = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        confidence, pred = torch.max(probs, 1)
    return {
        "prediction": classes[pred.item()],
        "confidence": round(confidence.item()*100, 2)
    }
