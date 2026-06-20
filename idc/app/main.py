from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import io
import logging
from .model import predict_image

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Industrial Surface Defect Classifier",
    description="API for detecting industrial surface defects.",
    version="1.0.0"
)

@app.get("/")
def home():
    return {"status": "online", "message": "Industrial Defect Classifier API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Additional validation: check if image is not too small/large if needed
        
        result = predict_image(image)
        
        if "error" in result:
            logger.error(f"Prediction failed: {result['error']}")
            raise HTTPException(status_code=500, detail=result["error"])
            
        return result
    except Exception as e:
        logger.error(f"Unexpected error during prediction: {e}")
        raise HTTPException(status_code=500, detail="An unexpected error occurred during processing.")