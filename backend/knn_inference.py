"""Inference module for Brain ROI + 2D Haar DWT + GLCM + PCA(128) + k-NN (slot: cnn-1)."""

from __future__ import annotations

import io
import os
import time
import warnings
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from PIL import Image

_KNN_DWT_BUNDLE_CACHE: dict[str, dict[str, Any]] = {}

# Exact class mapping matching brainknn.ipynb: CLASS_NAMES = ["Meningioma", "Glioma", "Pituitary"]
CLASS_META_BY_NAME: dict[str, dict[str, str]] = {
    "Meningioma": {
        "id": "meningioma",
        "label": "Meningioma Tumor",
        "viLabel": "U màng não (Meningioma)",
        "color": "#f59e0b",
    },
    "Glioma": {
        "id": "glioma",
        "label": "Glioma Tumor",
        "viLabel": "U thần kinh đệm (Glioma)",
        "color": "#ef4444",
    },
    "Pituitary": {
        "id": "pituitary",
        "label": "Pituitary Tumor",
        "viLabel": "U tuyến yên (Pituitary)",
        "color": "#8b5cf6",
    },
}

HEATMAP_FOCUS: dict[str, dict[str, float]] = {
    "glioma": {"x": 0.65, "y": 0.38, "r": 0.17},
    "meningioma": {"x": 0.31, "y": 0.48, "r": 0.16},
    "pituitary": {"x": 0.50, "y": 0.56, "r": 0.14},
}


def _inf_to_gray(img_input: Any) -> np.ndarray:
    arr = np.asarray(img_input)
    if arr.ndim == 3:
        src = arr if arr.dtype in (np.uint8, np.uint16, np.float32) else arr.astype(np.float32)
        if src.shape[2] == 1:
            gray = src[:, :, 0].astype(np.float32)
        elif src.shape[2] == 4:
            gray = cv2.cvtColor(src, cv2.COLOR_RGBA2GRAY).astype(np.float32)
        else:
            gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY).astype(np.float32)
    else:
        gray = arr.astype(np.float32)
    return np.nan_to_num(gray, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _inf_crop_roi_with_mask(
    gray_2d: np.ndarray, pad_ratio: float = 0.04
) -> tuple[np.ndarray, np.ndarray]:
    H, W = gray_2d.shape[:2]
    g_min, g_max = float(gray_2d.min()), float(gray_2d.max())
    if g_max - g_min < 1e-6:
        return gray_2d, np.ones((H, W), dtype=np.uint8)
    u8 = np.clip((gray_2d - g_min) / (g_max - g_min) * 255.0, 0, 255).astype(np.uint8)
    blur = cv2.GaussianBlur(u8, (5, 5), 0)
    thr_val, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (blur > max(thr_val * 0.5, 8.0)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, cc_map, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return gray_2d, np.ones((H, W), dtype=np.uint8)
    max_area = int(stats[1:, cv2.CC_STAT_AREA].max())
    keep_ids = [k for k in range(1, num_labels) if stats[k, cv2.CC_STAT_AREA] >= 0.05 * max_area]
    if not keep_ids:
        return gray_2d, np.ones((H, W), dtype=np.uint8)

    clean_mask = np.isin(cc_map, keep_ids).astype(np.uint8) * 255
    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(clean_mask, dtype=np.uint8)
    if contours:
        cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    else:
        filled = (clean_mask > 0).astype(np.uint8)

    x0 = min(int(stats[k, cv2.CC_STAT_LEFT]) for k in keep_ids)
    y0 = min(int(stats[k, cv2.CC_STAT_TOP]) for k in keep_ids)
    x1 = max(int(stats[k, cv2.CC_STAT_LEFT] + stats[k, cv2.CC_STAT_WIDTH]) for k in keep_ids)
    y1 = max(int(stats[k, cv2.CC_STAT_TOP] + stats[k, cv2.CC_STAT_HEIGHT]) for k in keep_ids)
    bw, bh = x1 - x0, y1 - y0
    if bw < 16 or bh < 16 or (bw * bh) < 0.05 * (H * W):
        return gray_2d, np.ones((H, W), dtype=np.uint8)

    pad_x, pad_y = int(round(bw * pad_ratio)), int(round(bh * pad_ratio))
    x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    x1, y1 = min(W, x1 + pad_x), min(H, y1 + pad_y)
    roi_gray = gray_2d[y0:y1, x0:x1]
    roi_mask = filled[y0:y1, x0:x1].astype(np.uint8)
    if roi_mask.sum() < 16:
        roi_mask = np.ones_like(roi_gray, dtype=np.uint8)
    return roi_gray, roi_mask


def _inf_normalize(img_2d: np.ndarray, brain_mask: np.ndarray | None) -> np.ndarray:
    img = img_2d.astype(np.float32)
    g_min, g_max = float(img.min()), float(img.max())
    if g_max - g_min < 1e-6:
        return np.zeros_like(img, dtype=np.float32)
    valid = (
        (brain_mask > 0)
        if (brain_mask is not None and int((brain_mask > 0).sum()) > 50)
        else (img > (g_min + 0.05 * (g_max - g_min)))
    )
    if int(valid.sum()) > 50:
        p1, p995 = np.percentile(img[valid], [1.0, 99.5])
        if p995 > p1:
            return np.clip((img - p1) / (p995 - p1), 0.0, 1.0).astype(np.float32)
    return np.clip((img - g_min) / (g_max - g_min + 1e-8), 0.0, 1.0).astype(np.float32)


def _inf_extract_dwt(gray_f: np.ndarray, levels: int = 4) -> np.ndarray:
    cur_ll = np.asarray(gray_f, dtype=np.float32)
    detail_stats: list[float] = []
    for _ in range(int(levels)):
        h = (cur_ll.shape[0] // 2) * 2
        w = (cur_ll.shape[1] // 2) * 2
        x = cur_ll[:h, :w]
        a, b, c, d = x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]
        ll = 0.5 * (a + b + c + d)
        lh = 0.5 * ((a + b) - (c + d))
        hl = 0.5 * ((a - b) + (c - d))
        hh = 0.5 * ((a - b) - (c - d))
        for sub in (lh, hl, hh):
            mh, mw = sub.shape[0] // 2, sub.shape[1] // 2
            for reg in (sub, sub[:mh, :mw], sub[:mh, mw:], sub[mh:, :mw], sub[mh:, mw:]):
                detail_stats.extend(
                    [
                        float(np.mean(np.abs(reg))),
                        float(np.std(reg)),
                        float(np.mean(reg * reg)),
                    ]
                )
        cur_ll = ll
    return np.concatenate([cur_ll.ravel().astype(np.float32), np.asarray(detail_stats, dtype=np.float32)])


def _inf_glcm_mask_props(
    q16: np.ndarray,
    region_mask: np.ndarray,
    levels: int = 16,
    distances: tuple[int, ...] = (1, 3),
) -> np.ndarray:
    H, W = q16.shape
    directions = ((0, 1), (-1, 1), (1, 0), (1, 1))
    ii, jj = np.indices((levels, levels), dtype=np.float64)
    diff = np.abs(ii - jj)
    diff2 = diff * diff
    hom_w = 1.0 / (1.0 + diff2)
    out = []
    for d in distances:
        acc = np.zeros(5, dtype=np.float64)
        n_valid = 0
        for r_off, c_off in directions:
            dr, dc = r_off * d, c_off * d
            r0_s, r0_e = (0, H - dr) if dr >= 0 else (-dr, H)
            r1_s, r1_e = (dr, H) if dr >= 0 else (0, H + dr)
            c0_s, c0_e = (0, W - dc) if dc >= 0 else (-dc, W)
            c1_s, c1_e = (dc, W) if dc >= 0 else (0, W + dc)
            if r0_e <= r0_s or c0_e <= c0_s:
                continue
            valid = region_mask[r0_s:r0_e, c0_s:c0_e] & region_mask[r1_s:r1_e, c1_s:c1_e]
            if not np.any(valid):
                continue
            p0 = q16[r0_s:r0_e, c0_s:c0_e][valid]
            p1 = q16[r1_s:r1_e, c1_s:c1_e][valid]
            mat = np.bincount(p0 * levels + p1, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
            mat = mat + mat.T
            total = mat.sum()
            if total <= 0.0:
                continue
            P = mat / total
            mu = float((P * ii).sum())
            var = float((P * ((ii - mu) ** 2)).sum())
            corr = float((P * (ii - mu) * (jj - mu)).sum() / var) if var > 1e-12 else 1.0
            acc += np.array(
                [
                    float((P * diff2).sum()),
                    float((P * diff).sum()),
                    float((P * hom_w).sum()),
                    float(np.sqrt(max(float((P * P).sum()), 0.0))),
                    corr,
                ],
                dtype=np.float64,
            )
            n_valid += 1
        out.append((acc / n_valid) if n_valid > 0 else np.zeros(5, dtype=np.float64))
    return np.concatenate(out).astype(np.float32)


def _inf_extract_glcm(
    gray_u8: np.ndarray,
    brain_mask: np.ndarray,
    levels: int = 16,
    distances: tuple[int, ...] = (1, 3),
) -> np.ndarray:
    H, W = gray_u8.shape[:2]
    q16 = np.clip(gray_u8 // 16, 0, levels - 1).astype(np.int32)
    b_bool = brain_mask > 0
    mid_h, mid_w = H // 2, W // 2
    q_tl = np.zeros_like(b_bool)
    q_tl[:mid_h, :mid_w] = True
    q_tr = np.zeros_like(b_bool)
    q_tr[:mid_h, mid_w:] = True
    q_bl = np.zeros_like(b_bool)
    q_bl[mid_h:, :mid_w] = True
    q_br = np.zeros_like(b_bool)
    q_br[mid_h:, mid_w:] = True
    masks = [b_bool, b_bool & q_tl, b_bool & q_tr, b_bool & q_bl, b_bool & q_br]
    vec = np.concatenate([_inf_glcm_mask_props(q16, m, levels=levels, distances=distances) for m in masks])
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _inf_transform_features(
    X: np.ndarray,
    scaler: Any,
    group_weights: tuple[float, ...] | list[float] | None,
    feat_slices: dict[str, tuple[int, int]],
    pca: Any,
) -> np.ndarray:
    Z = np.asarray(scaler.transform(np.asarray(X, dtype=np.float32)), dtype=np.float32)
    if group_weights is not None:
        parts = []
        for (s_start, s_end), w in zip(feat_slices.values(), group_weights):
            p = Z[:, s_start:s_end]
            p = (p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8)) * np.float32(w)
            parts.append(p)
        Z = np.hstack(parts).astype(np.float32)
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if pca is not None:
        Z = np.asarray(pca.transform(Z), dtype=np.float32)
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return Z


def _run_bundle_inference(pil_or_np_img: Any, b: dict[str, Any]) -> tuple[str, dict[str, float]]:
    knn_model = b["knn_model"]
    scaler = b["scaler"]
    group_weights = b.get("group_weights", None)
    pca = b.get("pca", None)
    train_priors = np.asarray(
        b.get("train_priors", [1.0 / len(b["class_names"])] * len(b["class_names"])),
        dtype=np.float64,
    )
    prior_alpha = float(b.get("prior_alpha", 0.0))
    feat_slices = b["feat_slices"]
    class_names = b["class_names"]
    img_size = int(b.get("img_size", 224))
    pad_ratio = float(b.get("pad_ratio", 0.04))
    dwt_levels = int(b.get("dwt_levels", 4))
    glcm_levels = int(b.get("glcm_levels", 16))
    glcm_distances = tuple(int(d) for d in b.get("glcm_distances", (1, 3)))

    roi_gray, roi_mask = _inf_crop_roi_with_mask(_inf_to_gray(pil_or_np_img), pad_ratio=pad_ratio)
    norm_gray = _inf_normalize(roi_gray, roi_mask)
    interp = (
        cv2.INTER_AREA
        if (norm_gray.shape[0] >= img_size and norm_gray.shape[1] >= img_size)
        else cv2.INTER_LINEAR
    )
    gray_f = cv2.resize(norm_gray, (img_size, img_size), interpolation=interp).astype(np.float32)
    b_mask = (
        cv2.resize(roi_mask.astype(np.uint8), (img_size, img_size), interpolation=cv2.INTER_NEAREST) > 0
    ).astype(np.uint8)
    gray_u8 = np.clip(gray_f * 255.0, 0, 255).astype(np.uint8)

    dwt_vec = _inf_extract_dwt(gray_f, levels=dwt_levels)
    glcm_vec = _inf_extract_glcm(gray_u8, b_mask, levels=glcm_levels, distances=glcm_distances)
    feat = np.nan_to_num(
        np.concatenate([dwt_vec, glcm_vec]), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32).reshape(1, -1)
    X_feat = _inf_transform_features(feat, scaler, group_weights, feat_slices, pca)

    assert np.isfinite(X_feat).all(), "Phát hiện giá trị không hợp lệ trong vector đặc trưng!"
    probs = np.asarray(knn_model.predict_proba(X_feat)[0], dtype=np.float64)
    if prior_alpha != 0.0:
        probs = probs / (train_priors**prior_alpha + 1e-12)
        probs = probs / (probs.sum() + 1e-12)
    assert np.isfinite(probs).all(), "Phát hiện giá trị không hợp lệ trong xác suất dự đoán!"
    pred_idx = int(np.argmax(probs))
    return str(class_names[pred_idx]), {str(n): float(p) for n, p in zip(class_names, probs)}


def _load_bundle_quietly(path: str) -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
        return joblib.load(path)


def predict_mri_knn(
    pil_or_np_img: Any, bundle_path: str | Path = "best_knn_dwt_glcm.joblib"
) -> tuple[str, dict[str, float]]:
    """Dự đoán loại khối u não từ một lát cắt MRI -> (pred_label, probs_dict)."""
    abs_path = os.path.abspath(str(bundle_path))
    if abs_path not in _KNN_DWT_BUNDLE_CACHE:
        _KNN_DWT_BUNDLE_CACHE[abs_path] = _load_bundle_quietly(abs_path)
    return _run_bundle_inference(pil_or_np_img, _KNN_DWT_BUNDLE_CACHE[abs_path])


def _decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes to Grayscale 2D, RGB 3D, or RGBA 3D array matching PIL conventions."""
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if decoded is not None:
        if decoded.ndim == 2:
            return decoded
        if decoded.ndim == 3:
            if decoded.shape[2] == 3:
                return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            if decoded.shape[2] == 4:
                return cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGBA)
            if decoded.shape[2] == 1:
                return decoded[:, :, 0]
    with Image.open(io.BytesIO(image_bytes)) as pil_img:
        if pil_img.mode in ("L", "I", "I;16", "F", "RGB", "RGBA"):
            return np.asarray(pil_img)
        return np.asarray(pil_img.convert("RGB"))


class KnnDwtGlcmPredictor:
    """Pre-loaded Brain ROI + 2D Haar DWT + GLCM + PCA(128) + k-NN predictor (slot: cnn-1)."""

    def __init__(self, bundle_path: str | Path, preload: bool = True):
        self.bundle_path = os.path.abspath(str(bundle_path))
        self.bundle: dict[str, Any] | None = None
        self._loaded_mtime: float | None = None
        if preload and self.checkpoint_exists():
            self._ensure_loaded()

    def checkpoint_exists(self) -> bool:
        return os.path.isfile(self.bundle_path)

    def is_loaded(self) -> bool:
        return self.bundle is not None

    def reload(self) -> None:
        self.bundle = None
        self._loaded_mtime = None
        _KNN_DWT_BUNDLE_CACHE.pop(self.bundle_path, None)
        if self.checkpoint_exists():
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if not self.checkpoint_exists():
            raise FileNotFoundError(f"Model bundle not found: {self.bundle_path}")
        mtime = os.path.getmtime(self.bundle_path)
        if self.bundle is not None and self._loaded_mtime == mtime:
            return
        bundle = _load_bundle_quietly(self.bundle_path)
        self.bundle = bundle
        self._loaded_mtime = mtime
        _KNN_DWT_BUNDLE_CACHE[self.bundle_path] = bundle

    def feature_dimension_label(self) -> str:
        self._ensure_loaded()
        assert self.bundle is not None
        feat_slices = self.bundle.get("feat_slices", {})
        raw_dim = max((int(v[1]) for v in feat_slices.values()), default=426)
        pca_dim = self.bundle.get("pca_dim", None)
        if pca_dim is not None:
            return f"{raw_dim} → {int(pca_dim)} dims (PCA)"
        return f"{raw_dim} dims"

    def predict_from_array(self, pil_or_np_img: Any) -> tuple[list[dict[str, Any]], int]:
        self._ensure_loaded()
        assert self.bundle is not None
        t0 = time.perf_counter()
        _, probs_dict = _run_bundle_inference(pil_or_np_img, self.bundle)

        results: list[dict[str, Any]] = []
        for cname, prob_val in probs_dict.items():
            meta = CLASS_META_BY_NAME.get(cname, CLASS_META_BY_NAME["Glioma"])
            results.append(
                {
                    **meta,
                    "probability": round(float(prob_val) * 100.0, 1),
                }
            )
        results.sort(key=lambda item: item["probability"], reverse=True)
        latency_ms = max(1, int(round((time.perf_counter() - t0) * 1000)))
        return results, latency_ms

    def predict(self, image_bytes: bytes, feature: str = "dwt_glcm") -> dict[str, Any]:
        """Run full k-NN inference from raw image bytes and return FastAPI JSON response."""
        self._ensure_loaded()
        assert self.bundle is not None
        t0 = time.perf_counter()

        img_arr = _decode_image_bytes(image_bytes)
        _, probs_dict = _run_bundle_inference(img_arr, self.bundle)

        prob_items: list[dict[str, Any]] = []
        for cname, prob_val in probs_dict.items():
            meta = CLASS_META_BY_NAME.get(cname, CLASS_META_BY_NAME["Glioma"])
            prob_items.append(
                {
                    **meta,
                    "probability": round(float(prob_val) * 100.0, 1),
                }
            )
        prob_items.sort(key=lambda item: item["probability"], reverse=True)
        top = prob_items[0]
        latency_ms = max(1, int(round((time.perf_counter() - t0) * 1000)))

        return {
            "id": f"live-{int(time.time() * 1000)}",
            "modelId": "cnn-1",
            "modelName": "CV + k-NN (DWT & GLCM)",
            "feature": "dwt_glcm",
            "featureLabel": "DWT + GLCM",
            "predictedClass": top,
            "probabilities": prob_items,
            "inferenceTimeMs": latency_ms,
            "featureDimension": self.feature_dimension_label(),
            "mode": "live",
            "timestamp": time.strftime("%H:%M:%S"),
            "heatmapFocus": HEATMAP_FOCUS.get(top["id"], HEATMAP_FOCUS["glioma"]),
        }
