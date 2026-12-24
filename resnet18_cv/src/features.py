"""Feature extraction: Brain-masked normalization, CLAHE, and Sobel Edge."""

import cv2
import numpy as np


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
    """Return float32 array of shape (3, H, W) in [0, 1]: [Grayscale, CLAHE, Sobel]."""
    arr = np.array(img_input)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    gray_res = cv2.resize(normalize_on_brain(gray), (img_size, img_size), interpolation=cv2.INTER_AREA)
    u8 = (gray_res * 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8).astype(np.float32) / 255.0
    blur = cv2.GaussianBlur(u8, (3, 3), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    sobel = np.sqrt(gx**2 + gy**2)
    sobel = (sobel / (sobel.max() + 1e-6)).astype(np.float32)
    return np.stack([gray_res, clahe, sobel], axis=0)
