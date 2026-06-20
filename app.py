import gradio as gr
from fastapi import FastAPI
from idc.app.main import app as fastapi_app
from idc.app.model import predict_image

# 1. Define the Gradio Prediction Function
def ui_predict(image):
    if image is None:
        return "Please upload an image."
    result = predict_image(image)
    return {
        "Defect Type": result['prediction'],
        "Confidence": f"{result['confidence']}%"
    }

# 2. Build the Gradio Interface
interface = gr.Interface(
    fn=ui_predict,
    inputs=gr.Image(type="pil", label="Upload Surface Image"),
    outputs=gr.JSON(label="Analysis Result"),
    title="🏭 Industrial Surface Defect Classifier",
    description="This AI model detects defects such as Crazing, Inclusion, Patches, Pitted Surface, Rolled-in Scale, and Scratches in metal surfaces.",
    examples=["sample.jpg", "scratch_test.jpg"],
    theme="soft"
)

# 3. Mount Gradio onto FastAPI
# This allows both the API (/docs) and the UI (root /) to work together
app = gr.mount_gradio_app(fastapi_app, interface, path="/")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
