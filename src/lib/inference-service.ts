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
 * Gọi API thật nếu biến môi trường NEXT_PUBLIC_API_BASE_URL được cấu hình,
 * ngược lại trả về kết quả mô phỏng (mock) nhất quán để demo UX/UI trước khi gắn model.
 */
export async function runModelInference(
  req: InferenceRequest
): Promise<InferenceResult> {
  const apiBase = process.env.NEXT_PUBLIC_API_BASE_URL;
  const modelCfg = MODELS_CONFIG[req.modelId];

  // Khi bạn đã có backend Python (FastAPI / Flask), chỉ cần đặt NEXT_PUBLIC_API_BASE_URL
  if (apiBase && (req.file || req.imageUrl)) {
    try {
      let uploadBlob: Blob | null = req.file ?? null;
      if (!uploadBlob && req.imageUrl) {
        const imgRes = await fetch(req.imageUrl);
        if (imgRes.ok) uploadBlob = await imgRes.blob();
      }
      if (uploadBlob) {
        const formData = new FormData();
        formData.append("file", uploadBlob, req.imageName || "mri.png");
        formData.append("model_id", req.modelId);
        formData.append("feature", req.feature);
        formData.append("params", JSON.stringify(req.params));

        const res = await fetch(`${apiBase}${modelCfg.apiEndpoint}`, {
          method: "POST",
          body: formData,
        });

        if (res.ok) {
          const data = await res.json();
          return {
            ...data,
            mode: "live",
          };
        }
      }
    } catch {
      // Fallback smoothly to mock when backend is offline or checkpoint is missing
    }
  }

  // Mock inference (deterministic per image + model + feature)
  const simulatedDelay =
    req.modelId === "svm" ? 520 : req.modelId === "cnn-1" ? 760 : 880;
  await new Promise((resolve) => setTimeout(resolve, simulatedDelay));

  const seed = hashString(`${req.imageName}-${req.modelId}-${req.feature}`);

  // Determine top class
  const targetClassId: BrainClassId =
    req.expectedHint ??
    BRAIN_CLASSES[seed % BRAIN_CLASSES.length].id;

  // Base confidence depends slightly on model + feature so comparisons look realistic
  const modelBoost =
    req.modelId === "cnn-2" ? 93.5 : req.modelId === "cnn-1" ? 89.2 : 83.6;
  const featureBoost =
    req.feature === "clahe_sobel"
      ? 2.4
      : req.feature === "hog_hsv"
      ? 2.1
      : req.feature === "hog"
      ? 1.2
      : req.feature === "hsv"
      ? 0.5
      : 1.8;
  const jitter = ((seed % 34) - 12) / 10; // -1.2 to +2.1
  const topProb = Math.min(98.9, Math.max(71.5, modelBoost + featureBoost + jitter));

  const remaining = 100 - topProb;
  const rawWeights = BRAIN_CLASSES.map((c, idx) =>
    c.id === targetClassId ? 0 : ((seed >> (idx * 3)) % 40) + 10
  );
  const weightSum = rawWeights.reduce((a, b) => a + b, 0) || 1;

  const probabilities: ClassProbability[] = BRAIN_CLASSES.map((c, idx) => {
    const prob =
      c.id === targetClassId
        ? Number(topProb.toFixed(1))
        : Number(((rawWeights[idx] / weightSum) * remaining).toFixed(1));
    return {
      id: c.id,
      label: c.label,
      viLabel: c.viLabel,
      probability: prob,
      color: c.color,
    };
  }).sort((a, b) => b.probability - a.probability);

  const latencyJitter = (seed % 19) - 8;
  const inferenceTimeMs = Math.max(
    18,
    modelCfg.benchmark.avgLatencyMs + latencyJitter
  );

  const focusMap: Record<BrainClassId, { x: number; y: number; r: number }> = {
    glioma: { x: 0.65, y: 0.38, r: 0.17 },
    meningioma: { x: 0.31, y: 0.48, r: 0.16 },
    pituitary: { x: 0.5, y: 0.56, r: 0.14 },
  };

  return {
    id: `run-${Date.now()}-${seed % 1000}`,
    modelId: req.modelId,
    modelName: modelCfg.name,
    feature: req.feature,
    featureLabel: FEATURE_OPTIONS[req.feature].shortLabel,
    predictedClass: probabilities[0],
    probabilities,
    inferenceTimeMs,
    featureDimension: FEATURE_OPTIONS[req.feature].vectorDim,
    mode: "mock",
    timestamp: new Date().toLocaleTimeString("vi-VN"),
    heatmapFocus: focusMap[probabilities[0].id],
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

  // Accuracy target per model for realistic mock batch demo when API is not connected
  const targetAcc =
    modelId === "cnn-2" ? 0.94 : modelId === "cnn-1" ? 0.89 : 0.82;

  await new Promise((r) => setTimeout(r, 650));

  for (const item of items) {
    const gtIdx = classIndexMap[item.groundTruth];
    let predicted: BrainClassId | null = null;
    let confidence = 0;
    let latencyMs = 0;

    if (process.env.NEXT_PUBLIC_API_BASE_URL && (item.file || item.previewUrl)) {
      try {
        let uploadBlob: Blob | null = item.file ?? null;
        if (!uploadBlob && item.previewUrl.startsWith("/")) {
          const imgRes = await fetch(item.previewUrl);
          if (imgRes.ok) uploadBlob = await imgRes.blob();
        }
        if (uploadBlob) {
          const formData = new FormData();
          formData.append("file", uploadBlob, item.name || "mri.png");
          formData.append("model_id", modelId);
          formData.append("feature", feature);
          formData.append("params", "{}");
          const res = await fetch(
            `${process.env.NEXT_PUBLIC_API_BASE_URL}${modelCfg.apiEndpoint}`,
            { method: "POST", body: formData }
          );
          if (res.ok) {
            const data = await res.json();
            predicted = data.predictedClass.id as BrainClassId;
            confidence = Number(data.predictedClass.probability);
            latencyMs = Number(data.inferenceTimeMs);
          }
        }
      } catch {
        // Fallback to deterministic mock for this item
      }
    }

    if (!predicted) {
      const seed = hashString(`${item.name}-${modelId}-${feature}`);
      const roll = (seed % 100) / 100;
      const isCorrect = roll < targetAcc;
      const predIdx = isCorrect
        ? gtIdx
        : (gtIdx + 1 + (seed % 2)) % BRAIN_CLASSES.length;
      predicted = BRAIN_CLASSES[predIdx].id;
      confidence = isCorrect
        ? Number((84 + (seed % 14)).toFixed(1))
        : Number((54 + (seed % 22)).toFixed(1));
      latencyMs = Math.max(
        15,
        modelCfg.benchmark.avgLatencyMs + ((seed % 15) - 7)
      );
    }

    const predIdx = classIndexMap[predicted];
    matrix[gtIdx][predIdx] += 1;
    totalLatency += latencyMs;

    rows.push({
      id: item.id,
      name: item.name,
      previewUrl: item.previewUrl,
      groundTruth: item.groundTruth,
      predicted,
      confidence,
      correct: predIdx === gtIdx,
      latencyMs,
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
