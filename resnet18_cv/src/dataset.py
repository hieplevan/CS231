"""Dataset loading, patient-level splitting (zero data leakage), and PyTorch Dataset."""

import random

import numpy as np
import torch
from datasets import load_dataset
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

CLASS_NAMES = ["Meningioma", "Glioma", "Pituitary"]
NUM_CLASSES = len(CLASS_NAMES)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def load_jcbtd_splits(seed: int = 42):
    """Load chehablab/JCBTD and split 70/15/15 by patient_id using StratifiedGroupKFold."""
    ds = load_dataset("chehablab/JCBTD", split="train")
    raw_labels = np.array(ds["label"], dtype=np.int64)
    label_map = {v: i for i, v in enumerate(sorted(set(raw_labels.tolist())))}
    labels = np.array([label_map[v] for v in raw_labels], dtype=np.int64)
    pids = np.array(ds["patient_id"])

    idx_all = np.arange(len(ds))
    trainval_idx, test_idx = next(
        StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed).split(idx_all, labels, pids)
    )
    tr_rel, va_rel = next(
        StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed).split(
            trainval_idx, labels[trainval_idx], pids[trainval_idx]
        )
    )
    train_idx, val_idx = trainval_idx[tr_rel], trainval_idx[va_rel]

    assert set(pids[train_idx]).isdisjoint(pids[val_idx])
    assert set(pids[train_idx]).isdisjoint(pids[test_idx])
    assert set(pids[val_idx]).isdisjoint(pids[test_idx])
    return ds, labels, train_idx, val_idx, test_idx


def compute_class_weights(labels: np.ndarray, train_idx: np.ndarray, device: torch.device) -> torch.Tensor:
    """Compute inverse-frequency class weights from the training split only."""
    counts = np.bincount(labels[train_idx], minlength=NUM_CLASSES).astype(np.float32)
    weights = len(train_idx) / (NUM_CLASSES * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


class BrainTumorDataset(Dataset):
    """Dataset returning ImageNet-normalized 3-ch [Grayscale, CLAHE, Sobel] tensors."""

    def __init__(self, X_3ch: np.ndarray, y: np.ndarray, indices: np.ndarray, augment: bool = False):
        self.X, self.y, self.indices, self.augment = X_3ch, y, indices, augment

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = self.indices[i]
        x = self.X[idx].copy()
        if self.augment and random.random() < 0.5:
            x = np.ascontiguousarray(x[:, :, ::-1])
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(x), torch.tensor(self.y[idx], dtype=torch.long)
