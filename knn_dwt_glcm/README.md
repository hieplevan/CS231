# Brain ROI + 2D Haar DWT + GLCM + k-NN — Mã nguồn thực nghiệm (CS231)

Thư mục này chứa mã nguồn thực nghiệm độc lập cho nhánh **`cnn-1` (`CV + k-NN (DWT & GLCM)`)** phân loại 3 loại khối u não MRI 2D (`Meningioma`, `Glioma`, `Pituitary`) trên bộ dữ liệu `chehablab/JCBTD`.

## Cấu trúc thư mục

```text
knn_dwt_glcm/
├── README.md
├── CS231_KNN_DWT_GLCM_Kaggle.ipynb   # Notebook huấn luyện, tối ưu hóa, ablation study & trực quan hóa
└── images_knn/                       # Hình ảnh kết quả thực nghiệm trên tập Test
    ├── knn_features_vis.jpg          # Minh họa Brain ROI (Otsu), Haar DWT mức 1, LL4 & lưới 2×2
    ├── knn_cm_compare.jpg            # So sánh Confusion Matrix: Baseline GLCM vs Proposed DWT+GLCM+k-NN
    ├── knn_ablation.jpg              # Ablation 5 cấu hình, độ nhạy theo k & Leave-One-Group-Out
    └── knn_demo_case.jpg             # Minh họa truy xuất 3 láng giềng gần nhất trên tập Test
```

## Trọng số mô hình đã huấn luyện

Gói mô hình đã huấn luyện (nén `joblib.dump(..., compress=3)`, `2.11 MB`) được đặt sẵn trong thư mục trọng số dùng chung của repo (không nhân bản để tránh nặng repo) và được backend FastAPI (`backend/main.py`, `backend/knn_inference.py`) nạp trực tiếp:

- [`../backend/models/best_knn_dwt_glcm.joblib`](../backend/models/best_knn_dwt_glcm.joblib)

## Kiến trúc Pipeline

1. **Tiền xử lý Brain ROI (`224×224`):** Chuyển ảnh xám → phân vùng sọ não bằng ngưỡng Otsu, phép toán hình thái học (Open/Close `5×5`), lọc thành phần liên thông (`≥ 5%` vùng lớn nhất), lấp đầy contour ngoài và mở rộng lề `4%` → chuẩn hóa cường độ theo phân vị `[1%, 99.5%]` bên trong vùng não → thay đổi kích thước về `224×224` (`INTER_NEAREST` cho mặt nạ `brain_mask`).
2. **Trích xuất đặc trưng kết hợp (426 chiều):**
   - **`LL4` (196 chiều):** Ảnh xấp xỉ mức 4 (`14×14`) từ biến đổi 2D Haar DWT 4 mức (`224 → 112 → 56 → 28 → 14`).
   - **`DWT_Detail` (180 chiều):** Thống kê `mean(|x|)`, `std(x)`, `energy = mean(x^2)` trên 12 băng chi tiết (`LH, HL, HH` ở mức 1..4) theo 5 vùng không gian (toàn băng + 4 góc phần tư `2×2`).
   - **`GLCM` (50 chiều):** Ma trận đồng xuất hiện 16 mức xám đối xứng chuẩn hóa tại khoảng cách `d ∈ (1, 3)` (trung bình 4 hướng `0°, 45°, 90°, 135°`), trích 5 đặc trưng Haralick (`Contrast`, `Dissimilarity`, `Homogeneity`, `Energy`, `Correlation`) trên 5 vùng (toàn vùng não + 4 góc phần tư `2×2`).
3. **Biến đổi đặc trưng & Phân loại k-NN:**
   - Chuẩn hóa `StandardScaler` → chuẩn hóa L2 từng nhóm với trọng số cân bằng `(1.0, 1.0, 1.0)` → giảm chiều `PCA(128)`.
   - Bộ phân loại `KNeighborsClassifier(n_neighbors=11, metric="manhattan", weights="uniform")` kết hợp hiệu chỉnh xác suất bù lệch lớp theo phân bố tần suất tập Train (`prior_alpha = 1.0`).

## Kết quả thực nghiệm trên tập Test (`chehablab/JCBTD`)

Phân chia 2 tầng theo **`patient_id`** (`StratifiedGroupKFold`, `SEED=42`, không giao mã bệnh nhân giữa 3 tập): Train `2,082` lát cắt (`166` BN, tăng cường lật ngang thành `4,164` mẫu) / Val `452` lát cắt (`33` BN) / Test `530` lát cắt (`34` BN).

| Cấu hình | Số chiều | Test Accuracy | Macro Precision | Macro Recall | Macro-F1 | Macro-AUC |
|---|---:|---:|---:|---:|---:|---:|
| 1. Baseline: Raw Gray + Global GLCM + k-NN | 10 | 66.04% | 0.6525 | 0.6611 | 0.6521 | 0.8072 |
| 2. Brain ROI + GLCM 5 vùng + k-NN | 50 | 62.64% | 0.6074 | 0.6260 | 0.6092 | 0.7871 |
| 3. Brain ROI + 2D Haar DWT (4 mức) + k-NN | 376 | 78.11% | 0.8117 | 0.7710 | 0.7587 | 0.9096 |
| 4. Brain ROI + DWT + GLCM + Tuned k-NN (`alpha=0`) | 426 → 128 | 76.23% | 0.7765 | 0.7632 | 0.7392 | 0.9148 |
| **5. Proposed: Brain ROI + DWT + GLCM + PCA(128) + k-NN (`k=11, manhattan, alpha=1.0`)** | **426 → 128** | **77.36%** | **0.7660** | **0.7960** | **0.7681** | **0.9166** |
