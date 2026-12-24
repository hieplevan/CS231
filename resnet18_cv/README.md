# ResNet-18 + CV (CLAHE & Sobel) — Mã nguồn huấn luyện (CS231)

Thư mục này chứa mã nguồn huấn luyện độc lập cho nhánh **`cnn-2` (`ResNet-18 + CV`)** phân loại 3 loại khối u não (`Meningioma`, `Glioma`, `Pituitary`) trên bộ dữ liệu `chehablab/JCBTD`.

## Cấu trúc thư mục

```text
resnet18_cv/
├── README.md
├── requirements.txt
└── src/
    ├── __init__.py
    ├── features.py   # Chuẩn hóa vùng não [1%, 99.5%], CLAHE (8×8, clip=2.0), Sobel Edge (3×3)
    ├── dataset.py    # Tải chehablab/JCBTD + chia 70/15/15 theo patient_id (Zero Data Leakage)
    ├── model.py      # ResNet-18 Pretrained ImageNet + Dropout(0.4) -> Linear(512 -> 3)
    └── train.py      # Huấn luyện (Diff LR 1e-4 / 1e-3, AdamW, Cosine LR, Class-Weighted CE)
```

## Checkpoint đã huấn luyện

Checkpoint chuẩn của nhánh này **đã có sẵn trong repo** (không nhân bản để tránh nặng repo) và được backend FastAPI (`backend/main.py`, `backend/resnet18_cv.py`) sử dụng trực tiếp:

- [`../backend/checkpoints/best_resnet18_cv.pth`](../backend/checkpoints/best_resnet18_cv.pth)

## Cài đặt & Chạy huấn luyện

```bash
pip install -r resnet18_cv/requirements.txt
python resnet18_cv/src/train.py
```

## Kết quả thực nghiệm trên tập Test (`chehablab/JCBTD`)

Chia theo **`patient_id`** (`StratifiedGroupKFold`, `SEED=42`, 0 bệnh nhân trùng giữa 3 tập): Train `2,082` ảnh (`166` BN) / Val `452` ảnh (`33` BN) / Test `530` ảnh (`34` BN).

| Phương pháp | Test Accuracy | Macro-F1 | Macro-AUC | Số lỗi / 530 |
|---|---:|---:|---:|---:|
| Baseline: ResNet-18 (`Gray x3`) | 96.42% | 0.9642 | 0.9962 | 19 / 530 |
| **Proposed: `ResNet-18 + CV (CLAHE & Sobel)`** | **97.36%** | **0.9734** | **0.9981** | **14 / 530** |
