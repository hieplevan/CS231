export type ModelId = "svm" | "cnn-1" | "cnn-2";

export type FeatureType = "hog" | "hsv" | "hog_hsv" | "original";

export interface FeatureOption {
  id: FeatureType;
  label: string;
  shortLabel: string;
  description: string;
  badge: string;
  vectorDim: string;
}

export interface ModelConfig {
  id: ModelId;
  name: string;
  shortName: string;
  badgeVariant: "info" | "purple" | "success";
  route: string;
  description: string;
  defaultFeature: FeatureType;
  supportedFeatures: FeatureType[];
  apiEndpoint: string;
  benchmark: {
    accuracy: number;
    f1Score: number;
    precision: number;
    recall: number;
    avgLatencyMs: number;
  };
}

export const BRAIN_CLASSES = [
  {
    id: "glioma",
    label: "Glioma Tumor",
    viLabel: "U thần kinh đệm (Glioma)",
    color: "#ef4444",
    severity: "high" as const,
  },
  {
    id: "meningioma",
    label: "Meningioma Tumor",
    viLabel: "U màng não (Meningioma)",
    color: "#f59e0b",
    severity: "medium" as const,
  },
  {
    id: "pituitary",
    label: "Pituitary Tumor",
    viLabel: "U tuyến yên (Pituitary)",
    color: "#8b5cf6",
    severity: "medium" as const,
  },
] as const;

export type BrainClassId = (typeof BRAIN_CLASSES)[number]["id"];

export const FEATURE_OPTIONS: Record<FeatureType, FeatureOption> = {
  hog: {
    id: "hog",
    label: "HOG (Histogram of Oriented Gradients)",
    shortLabel: "HOG",
    description:
      "Trích xuất hướng gradient và cấu trúc biên cạnh, giúp nhận diện rõ ranh giới vùng tổn thương trên ảnh MRI.",
    badge: "Shape & Edge",
    vectorDim: "1,764 dims",
  },
  hsv: {
    id: "hsv",
    label: "HSV Color Space Histogram",
    shortLabel: "HSV",
    description:
      "Chuyển đổi không gian màu Hue-Saturation-Value để nắm bắt phân bố cường độ sáng và độ tương phản mô não.",
    badge: "Intensity & Color",
    vectorDim: "512 dims",
  },
  hog_hsv: {
    id: "hog_hsv",
    label: "HOG + HSV Fusion",
    shortLabel: "HOG + HSV",
    description:
      "Kết hợp đồng thời đặc trưng cấu trúc cạnh (HOG) và phân bố cường độ (HSV) để tăng độ ổn định khi phân loại.",
    badge: "Hybrid",
    vectorDim: "2,276 dims",
  },
  original: {
    id: "original",
    label: "Ảnh MRI gốc (Raw / Grayscale)",
    shortLabel: "Original",
    description:
      "Đưa trực tiếp ma trận điểm ảnh MRI đã chuẩn hóa kích thước vào mạng CNN để tự động học đặc trưng.",
    badge: "End-to-End",
    vectorDim: "224 × 224 × 3",
  },
};

export const MODELS_CONFIG: Record<ModelId, ModelConfig> = {
  svm: {
    id: "svm",
    name: "Feature + SVM",
    shortName: "Feature + SVM",
    badgeVariant: "info",
    route: "/models/svm",
    description:
      "Trích xuất đặc trưng HOG / HSV kết hợp bộ phân loại Support Vector Machine.",
    defaultFeature: "hog",
    supportedFeatures: ["hog", "hsv", "hog_hsv"],
    apiEndpoint: "/api/predict/svm",
    benchmark: {
      accuracy: 86.4,
      f1Score: 85.8,
      precision: 86.9,
      recall: 85.1,
      avgLatencyMs: 38,
    },
  },
  "cnn-1": {
    id: "cnn-1",
    name: "CNN Model 1",
    shortName: "CNN Model 1",
    badgeVariant: "purple",
    route: "/models/cnn-1",
    description:
      "Mạng nơ-ron tích chập thứ nhất, hỗ trợ tiền xử lý HOG, HSV hoặc ảnh gốc.",
    defaultFeature: "hog",
    supportedFeatures: ["hog", "hsv", "hog_hsv", "original"],
    apiEndpoint: "/api/predict/cnn-1",
    benchmark: {
      accuracy: 92.7,
      f1Score: 92.4,
      precision: 93.1,
      recall: 92.0,
      avgLatencyMs: 64,
    },
  },
  "cnn-2": {
    id: "cnn-2",
    name: "CNN Model 2",
    shortName: "CNN Model 2",
    badgeVariant: "success",
    route: "/models/cnn-2",
    description:
      "Mạng nơ-ron tích chập thứ hai, hỗ trợ đầu vào HOG, HSV hoặc ảnh MRI gốc.",
    defaultFeature: "hsv",
    supportedFeatures: ["hog", "hsv", "hog_hsv", "original"],
    apiEndpoint: "/api/predict/cnn-2",
    benchmark: {
      accuracy: 95.8,
      f1Score: 95.6,
      precision: 96.0,
      recall: 95.4,
      avgLatencyMs: 82,
    },
  },
};

export const MODELS_LIST: ModelConfig[] = [
  MODELS_CONFIG.svm,
  MODELS_CONFIG["cnn-1"],
  MODELS_CONFIG["cnn-2"],
];
