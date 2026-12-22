"""FastAPI inference server for CS231 Brain Tumor demo web app.

Slots:
  - cnn-2: ResNet-18 + [Grayscale, CLAHE, Sobel] (wired — drop best_resnet18_cv.pth into checkpoints/)
  - svm:   placeholder for Teammate 1
  - cnn-1: placeholder for Teammate 2
"""

import os
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

try:
    from backend.resnet18_cv import HEATMAP_FOCUS, ResNet18CVPredictor
except ImportError:
    from resnet18_cv import HEATMAP_FOCUS, ResNet18CVPredictor

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
CNN2_CKPT = os.environ.get("CNN2_CHECKPOINT_PATH", str(CKPT_DIR / "best_resnet18_cv.pth"))
SVM_CKPT = os.environ.get("SVM_CHECKPOINT_PATH", str(CKPT_DIR / "svm_model.joblib"))
CNN1_CKPT = os.environ.get("CNN1_CHECKPOINT_PATH", str(CKPT_DIR / "cnn1_model.pth"))

VALID_FEATURES = {"hog", "hsv", "hog_hsv", "clahe_sobel", "original"}

app = FastAPI(title="CS231 Brain Tumor Inference API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

cnn2_predictor = ResNet18CVPredictor(CNN2_CKPT)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "models": {
            "svm": {
                "wired": False,
                "checkpoint_exists": os.path.isfile(SVM_CKPT),
                "path": SVM_CKPT,
            },
            "cnn-1": {
                "wired": False,
                "checkpoint_exists": os.path.isfile(CNN1_CKPT),
                "path": CNN1_CKPT,
            },
            "cnn-2": {
                "wired": True,
                "loaded": cnn2_predictor.model is not None,
                "checkpoint_exists": cnn2_predictor.checkpoint_exists(),
                "path": CNN2_CKPT,
            },
        },
    }


@app.post("/api/predict/{model_id}")
async def predict(
    model_id: str,
    file: UploadFile = File(...),
    feature: str = Form("clahe_sobel"),
    params: str = Form("{}"),
):
    image_bytes = await file.read()

    if model_id == "cnn-2":
        if not cnn2_predictor.checkpoint_exists():
            raise HTTPException(
                status_code=503,
                detail="Chưa có file backend/checkpoints/best_resnet18_cv.pth",
            )
        probs, latency_ms, visualizations = cnn2_predictor.predict(image_bytes)
        out_feature = feature if feature in VALID_FEATURES else "clahe_sobel"
        top = probs[0]
        return {
            "id": f"live-{int(time.time() * 1000)}",
            "modelId": "cnn-2",
            "modelName": "ResNet-18 + CV (CLAHE & Sobel)",
            "feature": out_feature,
            "featureLabel": "CLAHE + Sobel",
            "predictedClass": top,
            "probabilities": probs,
            "inferenceTimeMs": latency_ms,
            "featureDimension": "224 × 224 × 3",
            "timestamp": time.strftime("%H:%M:%S"),
            "heatmapFocus": HEATMAP_FOCUS.get(top["id"], HEATMAP_FOCUS["glioma"]),
            "visualizations": visualizations,
        }

    if model_id in ("svm", "cnn-1"):
        # TODO (Teammate 1 - svm / Teammate 2 - cnn-1):
        # Load your checkpoint from SVM_CKPT or CNN1_CKPT and return the same JSON schema as cnn-2 above.
        raise HTTPException(
            status_code=501,
            detail=f"Model '{model_id}' chưa tích hợp checkpoint — frontend sẽ tự dùng chế độ mock.",
        )

    raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
