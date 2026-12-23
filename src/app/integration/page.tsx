import { Code2, Server, CheckCircle2, ArrowRight } from "lucide-react";
import { MODELS_LIST } from "@/lib/models-config";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

const FASTAPI_SNIPPET = `from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import time

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.post("/api/predict/{model_id}")
async def predict(
    model_id: str,                 # "svm" | "cnn-1" | "cnn-2"
    file: UploadFile = File(...),  # Ảnh MRI não người dùng tải lên
    feature: str = Form("hog"),    # "hog" | "hsv" | "hog_hsv" | "original"
    params: str = Form("{}"),      # JSON tham số phụ (kernel, input_size...)
):
    t0 = time.time()
    image_bytes = await file.read()
    # TODO: 1. Trích xuất feature (HOG / HSV) theo biến 'feature'
    # TODO: 2. Chạy model tương ứng với 'model_id'
    return {
        "id": f"live-{int(time.time())}",
        "modelId": model_id,
        "modelName": model_id.upper(),
        "feature": feature,
        "featureLabel": feature.upper(),
        "predictedClass": {
            "id": "glioma", "label": "Glioma Tumor",
            "viLabel": "U thần kinh đệm (Glioma)",
            "probability": 94.5, "color": "#ef4444"
        },
        "probabilities": [...],
        "inferenceTimeMs": int((time.time() - t0) * 1000),
        "featureDimension": "1,764 dims",
        "timestamp": "12:00:00",
        "heatmapFocus": {"x": 0.65, "y": 0.38, "r": 0.16},
    }`;

export default function IntegrationPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">
          Hướng dẫn tích hợp Model thật (Backend API)
        </h1>
        <p className="mt-1 text-sm text-muted-foreground">
          Giao diện hiện tại đã tách riêng tầng gọi API tại{" "}
          <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs">
            src/lib/inference-service.ts
          </code>
          . Khi bạn train xong 3 model Python, chỉ cần nối URL backend là chạy ngay.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {MODELS_LIST.map((m) => (
          <Card key={m.id}>
            <CardHeader className="pb-2">
              <div className="flex items-center justify-between">
                <CardTitle className="text-sm">{m.name}</CardTitle>
                <Badge variant="outline">POST</Badge>
              </div>
              <CardDescription className="font-mono text-xs">
                {m.apiEndpoint}
              </CardDescription>
            </CardHeader>
            <CardContent className="text-xs text-muted-foreground space-y-1">
              <p>
                <strong>Features:</strong>{" "}
                {m.supportedFeatures.join(", ").toUpperCase()}
              </p>
              <p>
                <strong>File field:</strong> <code>file</code> (multipart/form-data)
              </p>
            </CardContent>
          </Card>
        ))}
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <Server className="h-4 w-4 text-muted-foreground" />
            Cách bật chế độ kết nối Backend thật
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-3 text-sm">
          <div className="flex items-start gap-2.5">
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-500" />
            <p>
              Copy file{" "}
              <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs">
                LBP_SVM_Brain_Tumor.pkl
              </code>{" "}
              (từ Colab) vào thư mục{" "}
              <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs">
                backend/models/
              </code>
              .
            </p>
          </div>
          <div className="flex items-start gap-2.5">
            <ArrowRight className="mt-0.5 h-4 w-4 shrink-0 text-primary" />
            <p>
              Cài thư viện và bật FastAPI server tại thư mục{" "}
              <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs">
                backend
              </code>
              :{" "}
              <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs">
                pip install -r requirements.txt &amp;&amp; uvicorn main:app --reload --port 8000
              </code>
            </p>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <Code2 className="h-4 w-4 text-muted-foreground" />
            Mẫu Backend FastAPI (Python) tương thích sẵn
          </CardTitle>
          <CardDescription>
            Copy đoạn code này để tạo API nhận ảnh MRI + lựa chọn HOG/HSV từ giao diện
          </CardDescription>
        </CardHeader>
        <CardContent>
          <pre className="overflow-x-auto rounded-lg border border-border bg-zinc-950 p-4 font-mono text-xs leading-relaxed text-zinc-100">
            <code>{FASTAPI_SNIPPET}</code>
          </pre>
        </CardContent>
      </Card>
    </div>
  );
}
