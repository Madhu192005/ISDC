import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, "..", "dataset", "NEU-DET", "train", "images")
VAL_DIR = os.path.join(BASE_DIR, "..", "dataset", "NEU-DET", "validation", "images")
MODELS_DIR = os.path.join(BASE_DIR, "models")
for d in [TRAIN_DIR, VAL_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)
# Check if dataset has subfolders (classes), otherwise ImageFolder will fail
if not os.listdir(TRAIN_DIR) or not os.listdir(VAL_DIR):
    print("Error: The dataset directories are empty. Please add class folders with images.")
    print(f"Train directory: {TRAIN_DIR}")
    print(f"Validation directory: {VAL_DIR}")
    sys.exit(1)
# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Transforms
train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor()
])
val_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])
# Datasets
train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)
val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)
# DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)
val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)
# Load pretrained ResNet18
model = models.resnet18(weights="DEFAULT")
# Replace final layer
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 6)
model = model.to(device)
# Loss & Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
best_acc = 0
epochs_no_improve = 0
# Training Loop
for epoch in range(10):
    model.train()
    running_loss = 0
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    # Validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    acc = 100 * correct / total
    print(
        f"Epoch {epoch+1}/10 "
        f"Loss={running_loss:.4f} "
        f"Val Accuracy={acc:.2f}%"
    )
    
    # Early Stopping Logic
    if acc > best_acc:
        best_acc = acc
        epochs_no_improve = 0
        torch.save(
            model.state_dict(),
            os.path.join(MODELS_DIR, "best_model.pth")
        )
        print("Model Saved (Accuracy Improved)!")
    else:
        epochs_no_improve += 1
        print(f"No improvement for {epochs_no_improve} epoch(s).")
        
    if epochs_no_improve >= 3:
        print(f"Early stopping triggered after {epoch+1} epochs.")
        break

print(f"\nTraining Complete. Best Accuracy: {best_acc:.2f}%")
print(TRAIN_DIR)
print(VAL_DIR)