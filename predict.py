import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import sys
import os
classes = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]
# Get image path from command line or use default
image_path = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"
if not os.path.exists(image_path):
    print(f"Error: File {image_path} not found.")
    sys.exit(1)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 6)
model.load_state_dict(
    torch.load("idc/models/best_model.pth", map_location=device)
)
model.eval()
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])
image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0)
with torch.no_grad():
    output = model(image)
    pred = torch.argmax(output, dim=1)
print(f"Image: {image_path}")
print("Prediction:", classes[pred.item()])
