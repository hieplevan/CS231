import { type BrainClassId } from "./models-config";

export interface SampleBrainScan {
  id: string;
  name: string;
  fileName: string;
  expectedClass: BrainClassId;
  modality: string;
  description: string;
  dataUrl: string;
  lesionCenter: { x: number; y: number; r: number };
}

export const SAMPLE_BRAIN_SCANS: SampleBrainScan[] = [
  {
    id: "sample-glioma",
    name: "MRI Glioma",
    fileName: "glioma_1_pid96587.png",
    expectedClass: "glioma",
    modality: "T1-CE (Test Set • PID 96587)",
    description: "Ảnh MRI thật từ tập Test — khối u thần kinh đệm (Glioma)",
    lesionCenter: { x: 0.62, y: 0.42, r: 0.14 },
    dataUrl: "/samples/glioma_1_pid96587.png",
  },
  {
    id: "sample-meningioma",
    name: "MRI Meningioma",
    fileName: "meningioma_1_pid100360.png",
    expectedClass: "meningioma",
    modality: "T1-CE (Test Set • PID 100360)",
    description: "Ảnh MRI thật từ tập Test — u màng não (Meningioma)",
    lesionCenter: { x: 0.34, y: 0.56, r: 0.13 },
    dataUrl: "/samples/meningioma_1_pid100360.png",
  },
  {
    id: "sample-pituitary",
    name: "MRI Pituitary",
    fileName: "pituitary_1_pid110518.png",
    expectedClass: "pituitary",
    modality: "T1-CE (Test Set • PID 110518)",
    description: "Ảnh MRI thật từ tập Test — u tuyến yên (Pituitary)",
    lesionCenter: { x: 0.5, y: 0.56, r: 0.11 },
    dataUrl: "/samples/pituitary_1_pid110518.png",
  },
];
