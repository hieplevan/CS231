"""Training, evaluation, and entrypoint for ResNet-18 + CV features (CS231)."""

import os
import random
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from src.dataset import BrainTumorDataset, compute_class_weights, load_jcbtd_splits
from src.features import extract_3ch_cv_features
from src.model import build_resnet18


def seed_everything(seed: int = 42):
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    """Run one training epoch and return average loss."""
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> dict:
    """Evaluate model and return loss, accuracy, balanced accuracy, Macro-F1, and Macro-AUC."""
    model.eval()
    total_loss, preds, probs, targets = 0.0, [], [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total_loss += criterion(logits, yb).item() * xb.size(0)
        p = F.softmax(logits, dim=1)
        probs.append(p.cpu().numpy())
        preds.append(p.argmax(1).cpu().numpy())
        targets.append(yb.cpu().numpy())

    y_true, y_pred, y_prob = np.concatenate(targets), np.concatenate(preds), np.concatenate(probs)
    return {
        "loss": total_loss / len(y_true),
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "macro_auc": float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")),
        "errors": int((y_true != y_pred).sum()),
    }


def run_training(X_3ch, labels, train_idx, val_idx, test_idx,
                 epochs: int = 20, batch_size: int = 32, save_path: str = "best_resnet18_cv.pth",
                 seed: int = 42, device=None) -> dict:
    """Fine-tune ResNet-18 with differential LR and save the best checkpoint by Val Macro-F1."""
    seed_everything(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_ld = DataLoader(BrainTumorDataset(X_3ch, labels, train_idx, augment=True), batch_size=batch_size, shuffle=True)
    va_ld = DataLoader(BrainTumorDataset(X_3ch, labels, val_idx), batch_size=batch_size)
    te_ld = DataLoader(BrainTumorDataset(X_3ch, labels, test_idx), batch_size=batch_size)

    model = build_resnet18().to(device)
    criterion = nn.CrossEntropyLoss(weight=compute_class_weights(labels, train_idx, device))
    backbone = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": 1e-4}, {"params": model.fc.parameters(), "lr": 1e-3}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_f1, t0 = -1.0, time.time()
    for ep in range(1, epochs + 1):
        tr_loss = train_one_epoch(model, tr_ld, criterion, optimizer, device)
        scheduler.step()
        va = evaluate(model, va_ld, criterion, device)
        if va["macro_f1"] > best_f1:
            best_f1 = va["macro_f1"]
            torch.save(model.state_dict(), save_path)
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"Epoch {ep:02d}/{epochs} | TrLoss {tr_loss:.4f} | ValLoss {va['loss']:.4f} | ValAcc {va['acc']:.4f} | ValF1 {va['macro_f1']:.4f}")

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    res = evaluate(model, te_ld, criterion, device)
    res["time_s"] = round(time.time() - t0, 1)
    return res


def main():
    EPOCHS, BATCH_SIZE, IMG_SIZE = 20, 32, 224
    SAVE_PATH = "best_resnet18_cv.pth"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, labels, train_idx, val_idx, test_idx = load_jcbtd_splits()
    X_3ch = np.stack([extract_3ch_cv_features(ds[i]["image"], img_size=IMG_SIZE) for i in range(len(ds))]).astype(np.float32)

    res = run_training(X_3ch, labels, train_idx, val_idx, test_idx,
                       epochs=EPOCHS, batch_size=BATCH_SIZE, save_path=SAVE_PATH, device=device)
    print(f"Test | Macro-F1: {res['macro_f1']:.4f} | Acc: {res['acc']:.4f} | BalAcc: {res['bal_acc']:.4f} | AUC: {res['macro_auc']:.4f} | Errors: {res['errors']}/{len(test_idx)} | Time: {res['time_s']}s")


if __name__ == "__main__":
    main()
