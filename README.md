---
title: Industrial Defect Classifier
emoji: 🏭
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Industrial Surface Defect Classifier (ISDC)

A machine learning project designed to detect and classify industrial surface defects using computer vision.

## Features
- **FastAPI Core**: A high-performance API for real-time predictions.
- **Deep Learning**: Built with PyTorch and ResNet18.
- **Dockerized**: Easy deployment using containerization.
- **Defect Classes**: 
  - Crazing
  - Inclusion
  - Patches
  - Pitted Surface
  - Rolled-in Scale
  - Scratches

---

## How to Run

### 1. Simple Prediction (CLI)
To run a quick prediction on a sample image:
```powershell
.\idc\venv\Scripts\python predict.py
```

### 2. Start the API Server
To run the FastAPI server locally:
```powershell
.\idc\venv\Scripts\python -m uvicorn idc.app.main:app --reload
```
Once the server is running, you can access the interactive documentation at: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 3. Test the API (Prediction)
Use `curl` to send an image to the API:
```powershell
curl.exe -F "file=@sample.jpg" http://127.0.0.1:8000/predict
```

### 4. Build and Run with Docker
```powershell
# Build the image
docker build -t isdc-app .

# Run the container
docker run -p 7860:7860 isdc-app
```

### 5. Deploy to Hugging Face Spaces (Free Hosting)
1. Create a new Space on [Hugging Face](https://huggingface.co/new-space) with **SDK: Docker**.
2. Upload the `idc/` folder, `dockerfile`, and `.dockerignore`.
3. The Space will build automatically and host your API at `https://huggingface.co/spaces/YOUR_USER/YOUR_SPACE`.

