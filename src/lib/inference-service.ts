import {
  BRAIN_CLASSES,
  FEATURE_OPTIONS,
  MODELS_CONFIG,
  type BrainClassId,
  type FeatureType,
  type ModelId,
} from "./models-config";

export interface InferenceRequest {
  modelId: ModelId;
  feature: FeatureType;
  file?: File | null;
  imageUrl?: string;
  imageName: string;
  expectedHint?: BrainClassId;
  params: Record<string, string | number | boolean>;
}

export interface ClassProbability {
  id: BrainClassId;
  label: string;
  viLabel: string;
  probability: number; // 0..100
  color: string;
}

export interface InferenceVisualizations {
  grayscale: string;
  clahe: string;
  sobel: string;
}

export interface InferenceResult {
  id: string;
  modelId: ModelId;
  modelName: string;
  feature: FeatureType;
  featureLabel: string;
  predictedClass: ClassProbability;
  probabilities: ClassProbability[];
  inferenceTimeMs: number;
  featureDimension: string;
  mode: "mock" | "live";
  timestamp: string;
  heatmapFocus: { x: number; y: number; r: number };
  visualizations?: InferenceVisualizations;
}

function hashString(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return Math.abs(h);
}

/**
 * Gọi trực tiếp FastAPI backend (http://localhost:8000) để chạy suy luận thật.
 * Không dùng mock/dữ liệu giả.
 */
export async function runModelInference(
  req: InferenceRequest
): Promise<InferenceResult> {
  const apiBase =
    process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";
  const modelCfg = MODELS_CONFIG[req.modelId];

  let fileToSend = req.file ?? null;
  if (!fileToSend && req.imageUrl) {
    try {
      const imgRes = await fetch(req.imageUrl);
      const blob = await imgRes.blob();
      fileToSend = new File([blob], req.imageName || "mri.png", {
        type: blob.type || "image/png",
      });
    } catch {
      // handled below if still null
    }
  }

  if (!fileToSend) {
    throw new Error("Chưa có file ảnh để gửi tới mô hình.");
  }

  const formData = new FormData();
  formData.append("file", fileToSend);
  formData.append("model_id", req.modelId);
  formData.append("feature", req.feature);
  formData.append("params", JSON.stringify(req.params));

  let res: Response;
  try {
    res = await fetch(`${apiBase}${modelCfg.apiEndpoint}`, {
      method: "POST",
      body: formData,
    });
  } catch {
    throw new Error(
      `Không kết nối được tới FastAPI backend (${apiBase}). Hãy bật backend bằng lệnh: uvicorn backend.main:app --reload --port 8000`
    );
  }

  if (!res.ok) {
    let detail = `Lỗi API (${res.status})`;
    try {
      const errJson = await res.json();
      if (errJson?.detail) detail = String(errJson.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }

  const data = await res.json();
  return {
    ...data,
    mode: "live",
  };
}

export interface BatchTestInputItem {
  id: string;
  name: string;
  previewUrl: string;
  file?: File;
  groundTruth: BrainClassId;
}

export interface BatchPredictionRow {
  id: string;
  name: string;
  previewUrl: string;
  groundTruth: BrainClassId;
  predicted: BrainClassId;
  confidence: number;
  correct: boolean;
  latencyMs: number;
}

export interface BatchEvaluationResult {
  modelId: ModelId;
  modelName: string;
  feature: FeatureType;
  featureLabel: string;
  totalImages: number;
  correctCount: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  avgLatencyMs: number;
  confusionMatrix: number[][];
  rows: BatchPredictionRow[];
  timestamp: string;
}

export function inferLabelFromFilename(filename: string): BrainClassId {
  const lower = filename.toLowerCase();
  if (lower.includes("glioma")) return "glioma";
  if (lower.includes("meningioma")) return "meningioma";
  if (lower.includes("pituitary")) return "pituitary";
  const h = hashString(lower);
  return BRAIN_CLASSES[h % BRAIN_CLASSES.length].id;
}

export function computeMetricsFromMatrix(matrix: number[][]) {
  const n = matrix.length;
  let total = 0;
  let correct = 0;
  let sumPrecision = 0;
  let sumRecall = 0;
  let sumF1 = 0;
  let activeClasses = 0;

  for (let i = 0; i < n; i++) {
    let rowSum = 0;
    let colSum = 0;
    for (let j = 0; j < n; j++) {
      rowSum += matrix[i][j];
      colSum += matrix[j][i];
      total += matrix[i][j];
    }
    const tp = matrix[i][i];
    correct += tp;

    if (rowSum > 0 || colSum > 0) {
      activeClasses++;
      const prec = colSum > 0 ? tp / colSum : 0;
      const rec = rowSum > 0 ? tp / rowSum : 0;
      const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
      sumPrecision += prec;
      sumRecall += rec;
      sumF1 += f1;
    }
  }

  const denom = activeClasses || 1;
  return {
    totalImages: total,
    correctCount: correct,
    accuracy: total > 0 ? Number(((correct / total) * 100).toFixed(1)) : 0,
    precision: Number(((sumPrecision / denom) * 100).toFixed(1)),
    recall: Number(((sumRecall / denom) * 100).toFixed(1)),
    f1Score: Number(((sumF1 / denom) * 100).toFixed(1)),
  };
}

export async function runBatchInference(
  modelId: ModelId,
  feature: FeatureType,
  items: BatchTestInputItem[]
): Promise<BatchEvaluationResult> {
  const modelCfg = MODELS_CONFIG[modelId];
  const classIndexMap: Record<BrainClassId, number> = {
    glioma: 0,
    meningioma: 1,
    pituitary: 2,
  };

  const matrix = Array.from({ length: 3 }, () => [0, 0, 0]);
  const rows: BatchPredictionRow[] = [];
  let totalLatency = 0;

  for (const item of items) {
    const res = await runModelInference({
      modelId,
      feature,
      file: item.file ?? null,
      imageUrl: item.previewUrl,
      imageName: item.name,
      params: {},
    });

    const gtIdx = classIndexMap[item.groundTruth];
    const predIdx = classIndexMap[res.predictedClass.id];
    matrix[gtIdx][predIdx] += 1;
    totalLatency += res.inferenceTimeMs;

    rows.push({
      id: item.id,
      name: item.name,
      previewUrl: item.previewUrl,
      groundTruth: item.groundTruth,
      predicted: res.predictedClass.id,
      confidence: res.predictedClass.probability,
      correct: predIdx === gtIdx,
      latencyMs: res.inferenceTimeMs,
    });
  }

  const metrics = computeMetricsFromMatrix(matrix);

  return {
    modelId,
    modelName: modelCfg.name,
    feature,
    featureLabel: FEATURE_OPTIONS[feature].shortLabel,
    ...metrics,
    avgLatencyMs: items.length > 0 ? Math.round(totalLatency / items.length) : 0,
    confusionMatrix: matrix,
    rows,
    timestamp: new Date().toLocaleTimeString("vi-VN"),
  };
}
