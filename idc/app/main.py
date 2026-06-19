from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io
from .model import predict_image
app = FastAPI(
    title="Industrial Surface Defect Classifier"
)
@app.get("/")
def home():
    return {"message":"API Running"}
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(
        io.BytesIO(image_bytes)
    )
    result = predict_image(image)
    return result