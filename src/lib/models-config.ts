export type ModelId = "svm" | "cnn-1" | "cnn-2";

export type FeatureType =
  | "lbp"
  | "hog"
  | "intensity"
  | "original"
  | "clahe_sobel"
  | "dwt_glcm";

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
  lbp: {
    id: "lbp",
    label: "Spatial Multi-scale LBP (4×4 Grid)",
    shortLabel: "Spatial LBP",
    description:
      "Trích xuất kết cấu vi mô đa tỷ lệ (R=1, P=8 & R=2, P=16) trên lưới 4×4 vùng không gian.",
    badge: "Texture + Spatial",
    vectorDim: "448 dims",
  },
  hog: {
    id: "hog",
    label: "HOG (Histogram of Oriented Gradients)",
    shortLabel: "HOG",
    description:
      "Trích xuất hướng gradient (16×16 px/cell, 9 hướng) và chuẩn hóa L2-Hys trên khối 2×2.",
    badge: "Shape & Edge",
    vectorDim: "6,084 dims",
  },
  intensity: {
    id: "intensity",
    label: "Grayscale Intensity (4×4 Grid)",
    shortLabel: "Intensity",
    description:
      "Chia lưới 4×4 vùng không gian, tính histogram 16 mức sáng cùng trung bình & độ lệch chuẩn từng ô.",
    badge: "Intensity & Spatial",
    vectorDim: "288 dims",
  },
  clahe_sobel: {
    id: "clahe_sobel",
    label: "3-Channel CV Fusion (Grayscale + CLAHE + Sobel)",
    shortLabel: "CLAHE + Sobel",
    description:
      "Ghép 3 kênh đầu vào gồm ảnh MRI chuẩn hóa vùng não (Grayscale), tăng tương phản cục bộ (CLAHE) và biên cạnh (Sobel).",
    badge: "3-Ch Early Fusion",
    vectorDim: "224 × 224 × 3",
  },
  dwt_glcm: {
    id: "dwt_glcm",
    label: "Brain ROI + 2D Haar DWT (4-Level) + GLCM (2×2)",
    shortLabel: "DWT + GLCM",
    description:
      "Tách vùng sọ não Otsu (224×224), trích xuất 2D Haar Wavelet 4 mức (LL4 + 12 băng chi tiết) kết hợp GLCM 5 vùng, giảm chiều PCA(128).",
    badge: "Wavelet + Texture",
    vectorDim: "426 → 128 dims (PCA)",
  },
  original: {
    id: "original",
    label: "Ảnh MRI gốc (Raw / Grayscale)",
    shortLabel: "Original",
    description:
      "Đưa trực tiếp ma trận điểm ảnh MRI đã chuẩn hóa kích thước vào mạng CNN để tự động học đặc trưng.",
    badge: "End-to-End",
    vectorDim: "224 × 224 × 1",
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
      "Trích xuất đặc trưng Spatial LBP / HOG / Intensity (4×4) kết hợp RBF SVM.",
    defaultFeature: "lbp",
    supportedFeatures: ["lbp", "hog", "intensity"],
    apiEndpoint: "/api/predict/svm",
    benchmark: {
      accuracy: 96.8,
      f1Score: 96.2,
      precision: 96.2,
      recall: 96.2,
      avgLatencyMs: 32,
    },
  },
  "cnn-1": {
    id: "cnn-1",
    name: "CV + k-NN (DWT & GLCM)",
    shortName: "CV + k-NN",
    badgeVariant: "purple",
    route: "/models/cnn-1",
    description:
      "Tách vùng sọ não Otsu (Brain ROI), trích xuất đặc trưng đa phân giải 2D Haar Wavelet (DWT 4 mức) kết hợp GLCM lưới 2×2, giảm chiều PCA(128) và phân loại k-NN (k=11, Manhattan, bù lệch lớp α=1.0).",
    defaultFeature: "dwt_glcm",
    supportedFeatures: ["dwt_glcm"],
    apiEndpoint: "/api/predict/cnn-1",
    benchmark: {
      accuracy: 77.4,
      f1Score: 76.8,
      precision: 76.6,
      recall: 79.6,
      avgLatencyMs: 15,
    },
  },
  "cnn-2": {
    id: "cnn-2",
    name: "ResNet-18 + CV (CLAHE & Sobel)",
    shortName: "ResNet-18 + CV",
    badgeVariant: "success",
    route: "/models/cnn-2",
    description:
      "Transfer Learning ResNet-18 kết hợp 3 kênh đặc trưng [Grayscale, CLAHE, Sobel] trên tập chehablab/JCBTD (chia theo bệnh nhân).",
    defaultFeature: "clahe_sobel",
    supportedFeatures: ["clahe_sobel"],
    apiEndpoint: "/api/predict/cnn-2",
    benchmark: {
      accuracy: 97.4,
      f1Score: 97.3,
      precision: 97.4,
      recall: 97.3,
      avgLatencyMs: 45,
    },
  },
};

export const MODELS_LIST: ModelConfig[] = [
  MODELS_CONFIG.svm,
  MODELS_CONFIG["cnn-1"],
  MODELS_CONFIG["cnn-2"],
];
