import io
import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from skimage.feature import hog, local_binary_pattern

try:
    from backend.resnet18_cv import HEATMAP_FOCUS, ResNet18CVPredictor
except ImportError:
    from resnet18_cv import HEATMAP_FOCUS, ResNet18CVPredictor

try:
    from backend.knn_inference import KnnDwtGlcmPredictor
except ImportError:
    from knn_inference import KnnDwtGlcmPredictor

app = FastAPI(title="NeuroScan CV — Brain MRI Inference API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
CNN1_BUNDLE = MODELS_DIR / "best_knn_dwt_glcm.joblib"
knn_predictor = KnnDwtGlcmPredictor(CNN1_BUNDLE)
CNN2_CKPT = BASE_DIR / "checkpoints" / "best_resnet18_cv.pth"
cnn2_predictor = ResNet18CVPredictor(str(CNN2_CKPT))

IMAGE_SIZE = (224, 224)

# Khớp với CLASS_NAMES trong CV_(1).ipynb: ['Meningioma', 'Glioma', 'Pituitary']
CLASS_META = {
    "Meningioma": {
        "id": "meningioma",
        "label": "Meningioma Tumor",
        "viLabel": "U màng não (Meningioma)",
        "color": "#f59e0b",
        "focus": {"x": 0.31, "y": 0.48, "r": 0.16},
    },
    "Glioma": {
        "id": "glioma",
        "label": "Glioma Tumor",
        "viLabel": "U thần kinh đệm (Glioma)",
        "color": "#ef4444",
        "focus": {"x": 0.65, "y": 0.38, "r": 0.17},
    },
    "Pituitary": {
        "id": "pituitary",
        "label": "Pituitary Tumor",
        "viLabel": "U tuyến yên (Pituitary)",
        "color": "#8b5cf6",
        "focus": {"x": 0.5, "y": 0.56, "r": 0.14},
    },
}

FEATURE_LABELS = {
    "lbp": ("Spatial LBP", "448 dims"),
    "hog": ("HOG", "6,084 dims"),
    "intensity": ("Grayscale Intensity (4×4)", "288 dims"),
    "original": ("Original", "224 × 224 × 1"),
}

# Cache các model đã load từ thư mục backend/models/
LOADED_CHECKPOINTS: dict[str, dict[str, Any]] = {}

MODEL_FILES = {
    "svm:lbp": "LBP_SVM_Brain_Tumor.pkl",
    "svm:hog": "HOG_SVM_Brain_Tumor.pkl",
    "svm:intensity": "Intensity_SVM_Brain_Tumor.pkl",
}


def load_available_models() -> None:
    LOADED_CHECKPOINTS.clear()
    for key, fname in MODEL_FILES.items():
        fpath = MODELS_DIR / fname
        if fpath.exists():
            try:
                LOADED_CHECKPOINTS[key] = joblib.load(fpath)
            except Exception as exc:
                print(f"[WARN] Failed to load {fpath}: {exc}")


load_available_models()


def preprocess_gray(img: Image.Image) -> np.ndarray:
    gray = img.convert("L").resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    return np.asarray(gray, dtype=np.float32) / 255.0


def preprocess_rgb(img: Image.Image) -> np.ndarray:
    rgb = img.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    return np.asarray(rgb, dtype=np.float32) / 255.0


def extract_hog(image_gray: np.ndarray) -> np.ndarray:
    return hog(
        image_gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    ).astype(np.float32)


def extract_intensity(
    image_gray: np.ndarray, grid: tuple[int, int] = (4, 4), bins: int = 16
) -> np.ndarray:
    h, w = image_gray.shape
    gh, gw = h // grid[0], w // grid[1]
    feats = []
    for r in range(grid[0]):
        for c in range(grid[1]):
            patch = image_gray[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
            hist, _ = np.histogram(patch.ravel(), bins=bins, range=(0.0, 1.0))
            hist = hist.astype(np.float32)
            hist /= hist.sum() + 1e-7
            stats = np.array([patch.mean(), patch.std()], dtype=np.float32)
            feats.append(np.concatenate([hist, stats]))
    return np.concatenate(feats).astype(np.float32)


def extract_lbp(image_gray: np.ndarray, grid: tuple[int, int] = (4, 4)) -> np.ndarray:
    img_u8 = np.clip(image_gray * 255.0, 0, 255).astype(np.uint8)
    h, w = img_u8.shape
    gh, gw = h // grid[0], w // grid[1]
    feats = []
    for P, R in [(8, 1), (16, 2)]:
        lbp = local_binary_pattern(img_u8, P=P, R=R, method="uniform")
        n_bins = P + 2
        for r in range(grid[0]):
            for c in range(grid[1]):
                patch = lbp[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
                hist, _ = np.histogram(patch.ravel(), bins=n_bins, range=(0, n_bins))
                hist = hist.astype(np.float32)
                hist /= hist.sum() + 1e-7
                feats.append(hist)
    return np.concatenate(feats).astype(np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / (e.sum() + 1e-12)


@app.get("/health")
def health() -> dict[str, Any]:
    loaded = list(LOADED_CHECKPOINTS.keys())
    if knn_predictor.is_loaded():
        loaded.append("cnn-1:dwt_glcm")
    return {
        "status": "ok",
        "models_dir": str(MODELS_DIR),
        "loaded_models": loaded,
    }


@app.post("/api/reload-models")
def reload_models() -> dict[str, Any]:
    load_available_models()
    knn_predictor.reload()
    loaded = list(LOADED_CHECKPOINTS.keys())
    if knn_predictor.is_loaded():
        loaded.append("cnn-1:dwt_glcm")
    return {"loaded_models": loaded}


@app.post("/api/predict/{model_id}")
async def predict(
    model_id: str,
    file: UploadFile = File(...),
    feature: str = Form("lbp"),
    params: str = Form("{}"),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_bytes = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    _ = json.loads(params) if params else {}

    if model_id == "cnn-2":
        if not cnn2_predictor.checkpoint_exists():
            raise HTTPException(
                status_code=503,
                detail=f"Chưa tìm thấy checkpoint ResNet-18 tại {CNN2_CKPT}",
            )
        probs, latency_ms, visualizations = cnn2_predictor.predict(raw_bytes)
        top = probs[0]
        return {
            "id": f"live-{int(time.time() * 1000)}",
            "modelId": "cnn-2",
            "modelName": "ResNet-18 + CV (CLAHE & Sobel)",
            "feature": feature or "clahe_sobel",
            "featureLabel": "CLAHE + Sobel",
            "predictedClass": top,
            "probabilities": probs,
            "inferenceTimeMs": latency_ms,
            "featureDimension": "224 × 224 × 3",
            "timestamp": time.strftime("%H:%M:%S"),
            "heatmapFocus": HEATMAP_FOCUS.get(top["id"], HEATMAP_FOCUS["glioma"]),
            "visualizations": visualizations,
        }

    if model_id == "cnn-1":
        if not knn_predictor.checkpoint_exists():
            raise HTTPException(
                status_code=503,
                detail=f"Chưa tìm thấy gói mô hình k-NN tại {CNN1_BUNDLE}",
            )
        return knn_predictor.predict(raw_bytes, feature=feature)

    img_gray = preprocess_gray(pil_img)

    if model_id != "svm":
        raise HTTPException(
            status_code=501,
            detail=f"Mô hình '{model_id}' chưa được tích hợp checkpoint trên backend.",
        )

    # Chọn checkpoint phù hợp cho svm
    ckpt_key = f"svm:{feature}"
    ckpt = LOADED_CHECKPOINTS.get(ckpt_key)

    if ckpt is None:
        expected_fname = MODEL_FILES.get(ckpt_key, f"{feature}_SVM_Brain_Tumor.pkl")
        raise HTTPException(
            status_code=503,
            detail=(
                f"Chưa tìm thấy file trọng số {expected_fname} trong {MODELS_DIR}. "
                f"Các model hiện có: {list(LOADED_CHECKPOINTS.keys())}"
            ),
        )

    ftype = ckpt.get("feature_type", feature)
    if ftype == "hog":
        feats = extract_hog(img_gray)
    elif ftype == "intensity":
        feats = extract_intensity(img_gray)
    else:
        feats = extract_lbp(img_gray)

    model = ckpt["model"]
    class_names: list[str] = ckpt.get("class_names", ["Meningioma", "Glioma", "Pituitary"])
    feats_2d = feats.reshape(1, -1)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feats_2d)[0]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(feats_2d)[0]
        probs = softmax(np.asarray(scores, dtype=np.float64))
    else:
        pred_idx = int(model.predict(feats_2d)[0])
        probs = np.zeros(len(class_names), dtype=np.float64)
        probs[pred_idx] = 1.0

    prob_items = []
    for idx, cname in enumerate(class_names):
        meta = CLASS_META.get(cname, CLASS_META["Glioma"])
        prob_items.append(
            {
                "id": meta["id"],
                "label": meta["label"],
                "viLabel": meta["viLabel"],
                "probability": round(float(probs[idx]) * 100.0, 1),
                "color": meta["color"],
                "_focus": meta["focus"],
            }
        )

    prob_items.sort(key=lambda x: x["probability"], reverse=True)
    top_focus = prob_items[0]["_focus"]
    for item in prob_items:
        item.pop("_focus", None)

    elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
    flabel, fdim = FEATURE_LABELS.get(feature, (feature.upper(), f"{feats.shape[0]} dims"))
    model_names = {
        "svm": "Feature + SVM",
        "cnn-1": "CV + k-NN (DWT & GLCM)",
        "cnn-2": "CNN Model 2",
    }

    return {
        "id": f"live-{int(time.time() * 1000)}",
        "modelId": model_id,
        "modelName": model_names.get(model_id, model_id),
        "feature": feature,
        "featureLabel": flabel,
        "predictedClass": prob_items[0],
        "probabilities": prob_items,
        "inferenceTimeMs": elapsed_ms,
        "featureDimension": fdim,
        "mode": "live",
        "timestamp": time.strftime("%H:%M:%S"),
        "heatmapFocus": top_focus,
    }
