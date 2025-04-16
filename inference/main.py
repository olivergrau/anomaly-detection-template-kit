from fastapi import FastAPI
from inference.service.router import router as inference_router
from inference.service.app_state import load_model_at_startup

app = FastAPI(
    title="Anomaly Detection API",
    description="API to run inference on grayscale fabric images using a pretrained DRAEM model.",
    version="1.0.0"
)

app.include_router(inference_router, prefix="/predict")

@app.on_event("startup")
async def startup_event():
    load_model_at_startup()
