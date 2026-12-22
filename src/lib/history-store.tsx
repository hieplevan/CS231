"use client";

import * as React from "react";
import { type FeatureType, type ModelId } from "./models-config";
import {
  type BatchEvaluationResult,
  type InferenceResult,
} from "./inference-service";

export interface DemoHistoryItem {
  id: string;
  kind: "single" | "batch";
  modelId: ModelId;
  feature: FeatureType;
  title: string;
  subtitle: string;
  dotColor: string;
  imageName?: string;
  thumbnailUrl?: string;
  result?: InferenceResult;
  batchResult?: BatchEvaluationResult;
  createdAt: string;
}

export interface SvmParams {
  kernel: "rbf" | "linear" | "poly";
  C: number;
  hog_cell_size: string;
  hsv_bins: string;
}

export interface CnnParams {
  input_size: string;
  confidence_threshold: number;
  grad_cam: boolean;
}

export interface ModelParamsMap {
  svm: SvmParams;
  "cnn-1": CnnParams;
  "cnn-2": CnnParams;
}

export const DEFAULT_MODEL_PARAMS: ModelParamsMap = {
  svm: {
    kernel: "rbf",
    C: 1.0,
    hog_cell_size: "8x8",
    hsv_bins: "8x8x8",
  },
  "cnn-1": {
    input_size: "224x224",
    confidence_threshold: 60,
    grad_cam: true,
  },
  "cnn-2": {
    input_size: "224x224",
    confidence_threshold: 60,
    grad_cam: true,
  },
};

interface HistoryContextValue {
  items: DemoHistoryItem[];
  batchResults: Partial<Record<ModelId, BatchEvaluationResult>>;
  modelParams: ModelParamsMap;
  addHistoryItem: (item: DemoHistoryItem) => void;
  removeHistoryItem: (id: string) => void;
  clearHistory: () => void;
  getHistoryItem: (id: string) => DemoHistoryItem | undefined;
  saveBatchResult: (res: BatchEvaluationResult) => void;
  updateModelParams: <K extends ModelId>(
    modelId: K,
    patch: Partial<ModelParamsMap[K]>
  ) => void;
}

const STORAGE_KEY = "neuroscan_demo_history_v2";
const BATCH_STORAGE_KEY = "neuroscan_batch_results_v1";
const PARAMS_STORAGE_KEY = "neuroscan_model_params_v1";
const MAX_ITEMS = 25;

const HistoryContext = React.createContext<HistoryContextValue | null>(null);

export async function createThumbnailDataUrl(src: string): Promise<string> {
  if (!src) return "";
  if (src.startsWith("data:image/svg+xml")) return src;
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      try {
        const size = 128;
        const canvas = document.createElement("canvas");
        canvas.width = size;
        canvas.height = size;
        const ctx = canvas.getContext("2d");
        if (!ctx) {
          resolve(src);
          return;
        }
        ctx.fillStyle = "#09090b";
        ctx.fillRect(0, 0, size, size);
        ctx.drawImage(img, 0, 0, size, size);
        resolve(canvas.toDataURL("image/jpeg", 0.78));
      } catch {
        resolve(src);
      }
    };
    img.onerror = () => resolve(src);
    img.src = src;
  });
}

export function HistoryProvider({ children }: { children: React.ReactNode }) {
  const [items, setItems] = React.useState<DemoHistoryItem[]>([]);
  const [batchResults, setBatchResults] = React.useState<
    Partial<Record<ModelId, BatchEvaluationResult>>
  >({});
  const [modelParams, setModelParams] =
    React.useState<ModelParamsMap>(DEFAULT_MODEL_PARAMS);
  const [hydrated, setHydrated] = React.useState(false);

  React.useEffect(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          setItems(parsed);
        }
      }
      const rawBatch = localStorage.getItem(BATCH_STORAGE_KEY);
      if (rawBatch) {
        const parsedBatch = JSON.parse(rawBatch);
        if (parsedBatch && typeof parsedBatch === "object") {
          setBatchResults(parsedBatch);
        }
      }
      const rawParams = localStorage.getItem(PARAMS_STORAGE_KEY);
      if (rawParams) {
        const parsedParams = JSON.parse(rawParams);
        if (parsedParams && typeof parsedParams === "object") {
          setModelParams({
            svm: { ...DEFAULT_MODEL_PARAMS.svm, ...parsedParams.svm },
            "cnn-1": { ...DEFAULT_MODEL_PARAMS["cnn-1"], ...parsedParams["cnn-1"] },
            "cnn-2": { ...DEFAULT_MODEL_PARAMS["cnn-2"], ...parsedParams["cnn-2"] },
          });
        }
      }
    } catch {
      // ignore storage errors
    } finally {
      setHydrated(true);
    }
  }, []);

  React.useEffect(() => {
    if (!hydrated) return;
    try {
      // Strip heavy row previewUrls inside batchResult before persisting
      const compactItems = items.map((it) =>
        it.batchResult
          ? {
              ...it,
              batchResult: {
                ...it.batchResult,
                rows: it.batchResult.rows.map((r) => ({ ...r, previewUrl: "" })),
              },
            }
          : it
      );
      localStorage.setItem(STORAGE_KEY, JSON.stringify(compactItems));

      const compactBatch: Partial<Record<ModelId, BatchEvaluationResult>> = {};
      (Object.keys(batchResults) as ModelId[]).forEach((k) => {
        const entry = batchResults[k];
        if (entry) {
          compactBatch[k] = {
            ...entry,
            rows: entry.rows.map((r) => ({ ...r, previewUrl: "" })),
          };
        }
      });
      localStorage.setItem(BATCH_STORAGE_KEY, JSON.stringify(compactBatch));
      localStorage.setItem(PARAMS_STORAGE_KEY, JSON.stringify(modelParams));
    } catch {
      // ignore quota errors
    }
  }, [items, batchResults, modelParams, hydrated]);

  const updateModelParams = React.useCallback(
    <K extends ModelId>(modelId: K, patch: Partial<ModelParamsMap[K]>) => {
      setModelParams((prev) => ({
        ...prev,
        [modelId]: { ...prev[modelId], ...patch },
      }));
    },
    []
  );

  const addHistoryItem = React.useCallback((item: DemoHistoryItem) => {
    setItems((prev) => [item, ...prev].slice(0, MAX_ITEMS));
  }, []);

  const removeHistoryItem = React.useCallback((id: string) => {
    setItems((prev) => prev.filter((it) => it.id !== id));
  }, []);

  const clearHistory = React.useCallback(() => {
    setItems([]);
  }, []);

  const getHistoryItem = React.useCallback(
    (id: string) => items.find((it) => it.id === id),
    [items]
  );

  const saveBatchResult = React.useCallback((res: BatchEvaluationResult) => {
    setBatchResults((prev) => ({ ...prev, [res.modelId]: res }));
  }, []);

  return (
    <HistoryContext.Provider
      value={{
        items,
        batchResults,
        modelParams,
        addHistoryItem,
        removeHistoryItem,
        clearHistory,
        getHistoryItem,
        saveBatchResult,
        updateModelParams,
      }}
    >
      {children}
    </HistoryContext.Provider>
  );
}

export function useDemoHistory() {
  const ctx = React.useContext(HistoryContext);
  if (!ctx) {
    throw new Error("useDemoHistory must be used within HistoryProvider");
  }
  return ctx;
}
