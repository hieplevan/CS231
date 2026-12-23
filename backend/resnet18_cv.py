"""Inference wrapper for ResNet-18 + [Grayscale, CLAHE, Sobel] (slot: cnn-2)."""

import base64
import io
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import resnet18

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

# Exact training order from CS231 src/dataset.py (0=Meningioma, 1=Glioma, 2=Pituitary)
CLASS_META = [
    {
        "id": "meningioma",
        "label": "Meningioma Tumor",
        "viLabel": "U màng não (Meningioma)",
        "color": "#f59e0b",
    },
    {
        "id": "glioma",
        "label": "Glioma Tumor",
        "viLabel": "U thần kinh đệm (Glioma)",
        "color": "#ef4444",
    },
    {
        "id": "pituitary",
        "label": "Pituitary Tumor",
        "viLabel": "U tuyến yên (Pituitary)",
        "color": "#8b5cf6",
    },
]

HEATMAP_FOCUS = {
    "glioma": {"x": 0.65, "y": 0.38, "r": 0.17},
    "meningioma": {"x": 0.31, "y": 0.48, "r": 0.16},
    "pituitary": {"x": 0.50, "y": 0.56, "r": 0.14},
}


def normalize_on_brain(img_2d: np.ndarray) -> np.ndarray:
    """Normalize intensity to [0, 1] using [1%, 99.5%] percentiles inside the brain mask."""
    img = img_2d.astype(np.float32)
    mask = img > (img.min() + 0.05 * (img.max() - img.min()))
    if mask.sum() > 50:
        p1, p995 = np.percentile(img[mask], [1.0, 99.5])
        if p995 > p1:
            return np.clip((img - p1) / (p995 - p1), 0.0, 1.0)
    return np.clip((img - img.min()) / (img.max() - img.min() + 1e-8), 0.0, 1.0)


def extract_3ch_cv_features(img_input, img_size: int = 224) -> np.ndarray:
    """Return float32 array (3, H, W) in [0, 1]: [Grayscale, CLAHE, Sobel]."""
    arr = np.array(img_input)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    gray_res = cv2.resize(
        normalize_on_brain(gray), (img_size, img_size), interpolation=cv2.INTER_AREA
    )
    u8 = (gray_res * 255).astype(np.uint8)

    clahe = (
        cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8).astype(np.float32)
        / 255.0
    )
    blur = cv2.GaussianBlur(u8, (3, 3), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    sobel = np.sqrt(gx**2 + gy**2)
    sobel = (sobel / (sobel.max() + 1e-6)).astype(np.float32)
    return np.stack([gray_res, clahe, sobel], axis=0).astype(np.float32)


def _encode_png_data_url(img_arr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_arr)
    if not ok:
        raise RuntimeError("Failed to encode visualization PNG")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class ResNet18CVPredictor:
    """Lazy-loading ResNet-18 predictor matching CS231 training architecture."""

    def __init__(self, checkpoint_path: str | Path, img_size: int = 224):
        self.checkpoint_path = str(checkpoint_path)
        self.img_size = img_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: nn.Module | None = None
        self._loaded_mtime: float | None = None

    def checkpoint_exists(self) -> bool:
        return os.path.isfile(self.checkpoint_path)

    def _ensure_loaded(self) -> None:
        if not self.checkpoint_exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}"
            )
        mtime = os.path.getmtime(self.checkpoint_path)
        if self.model is not None and self._loaded_mtime == mtime:
            return
        # weights=None avoids downloading ImageNet weights during inference
        model = resnet18(weights=None)
        model.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(model.fc.in_features, len(CLASS_META)),
        )
        state = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=True
        )
        model.load_state_dict(state)
        model.to(self.device).eval()
        self.model = model
        self._loaded_mtime = mtime

    @torch.no_grad()
    def predict(self, image_bytes: bytes) -> tuple[list[dict], int, dict[str, str]]:
        self._ensure_loaded()
        t0 = time.perf_counter()

        img = Image.open(io.BytesIO(image_bytes)).convert("L")
        x_raw = extract_3ch_cv_features(img, img_size=self.img_size)
        x = (x_raw - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(x).unsqueeze(0).to(self.device)

        probs = F.softmax(self.model(tensor), dim=1)[0].cpu().numpy()
        results = [
            {
                **meta,
                "probability": round(float(probs[i]) * 100.0, 1),
            }
            for i, meta in enumerate(CLASS_META)
        ]
        results.sort(key=lambda item: item["probability"], reverse=True)

        gray_u8 = np.clip(x_raw[0] * 255.0, 0, 255).astype(np.uint8)
        clahe_u8 = np.clip(x_raw[1] * 255.0, 0, 255).astype(np.uint8)
        sobel_u8 = np.clip(x_raw[2] * 255.0, 0, 255).astype(np.uint8)
        sobel_color = cv2.applyColorMap(sobel_u8, cv2.COLORMAP_INFERNO)
        visualizations = {
            "grayscale": _encode_png_data_url(gray_u8),
            "clahe": _encode_png_data_url(clahe_u8),
            "sobel": _encode_png_data_url(sobel_color),
        }

        latency_ms = max(1, int((time.perf_counter() - t0) * 1000))
        return results, latency_ms, visualizations
