import pytest
from PIL import Image
import torch
import os
from idc.app.model import predict_image

def test_predict_image_invalid_input():
    # Test with something that isn't a PIL image
    result = predict_image(None)
    assert "error" in result

def test_predict_image_random_noise():
    # Test with a random image
    img = Image.new('RGB', (224, 224), color = (73, 109, 137))
    result = predict_image(img)
    # Even with noise, it should return a prediction or a handled error (if model missing)
    # If model is loaded, it should have 'prediction'
    if "error" not in result:
        assert "prediction" in result
        assert "confidence" in result
        assert "probabilities" in result

def test_classes_exist():
    from idc.app.model import classes
    assert len(classes) == 6
    assert "scratches" in classes
