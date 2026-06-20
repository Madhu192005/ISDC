import torch
import torch.nn as nn
import os
from torchvision import models, transforms
from PIL import Image
from typing import Dict, Any, List
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

classes: List[str] = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]

device = torch.device("cpu")

def load_model():
    """Loads the model and weights safely."""
    try:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 6)
        
        BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pth")
        
        if not os.path.exists(MODEL_PATH):
            logger.error(f"Model file not found at {MODEL_PATH}")
            return None
            
        model.load_state_dict(
            torch.load(MODEL_PATH, map_location=device)
        )
        model.eval()
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return None

# Global model instance
model = load_model()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

def predict_image(image: Image.Image) -> Dict[str, Any]:
    """
    Predicts the defect class for a given PIL image.
    
    Args:
        image: PIL Image object
        
    Returns:
        Dictionary containing prediction and confidence.
    """
    if model is None:
        return {"error": "Model not loaded."}
        
    try:
        # Preprocessing
        image = image.convert("RGB")
        image = transform(image).unsqueeze(0)
        
        # Inference
        with torch.no_grad():
            outputs = model(image)
            probs = torch.softmax(outputs, dim=1)
            confidence, pred = torch.max(probs, 1)
            
        return {
            "prediction": classes[pred.item()],
            "confidence": round(confidence.item() * 100, 2),
            "probabilities": {classes[i]: round(probs[0][i].item() * 100, 2) for i in range(len(classes))}
        }
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {"error": str(e)}
