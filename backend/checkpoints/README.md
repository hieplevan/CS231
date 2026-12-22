# Thư mục lưu Checkpoint trọng số (CS231 Demo Web)

| Slot trên Web | File checkpoint | Trạng thái | Người phụ trách |
| :--- | :--- | :--- | :--- |
| **`cnn-2`** (`ResNet-18 + CV`) | `best_resnet18_cv.pth` (~42.7 MB) | Đã nối sẵn code tại `backend/resnet18_cv.py` | Thành viên 3 (nhánh ResNet-18) |
| **`svm`** (`Feature + SVM`) | `svm_model.joblib` *(hoặc `.pkl`)* | Chờ gắn loader tại `backend/app.py` | Thành viên 1 |
| **`cnn-1`** (`CNN Model 1`) | `cnn1_model.pth` | Chờ gắn loader tại `backend/app.py` | Thành viên 2 |

> **Lưu ý quan trọng về thứ tự nhãn:**
> Checkpoint `best_resnet18_cv.pth` được huấn luyện theo thứ tự **`0 = Meningioma, 1 = Glioma, 2 = Pituitary`** (khớp `src/dataset.py`), đã được ánh xạ đúng sang ID trên web (`meningioma`, `glioma`, `pituitary`) trong `backend/resnet18_cv.py`.

## Cách chạy Backend + Frontend

```bash
# 1. Cài thư viện Python (chỉ làm 1 lần)
pip install -r backend/requirements.txt

# 2. Thả file best_resnet18_cv.pth vào thư mục backend/checkpoints/

# 3. Chạy FastAPI ở cổng 8000 (chạy từ thư mục gốc repo CS231-web)
uvicorn backend.app:app --reload --port 8000
# Kiểm tra trạng thái nạp checkpoint: http://localhost:8000/api/health

# 4. Ở terminal khác, chạy Next.js (đã cấu hình NEXT_PUBLIC_API_BASE_URL=http://localhost:8000 trong .env.local)
npm install
npm run dev
```

*(Nếu chưa thả checkpoint của `svm` hoặc `cnn-1`, backend trả HTTP `501` và giao diện web sẽ tự động fallback sang chế độ `mock` không bị lỗi.)*
