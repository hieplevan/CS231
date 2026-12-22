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
    fileName: "mri_glioma_test.png",
    expectedClass: "glioma",
    modality: "T1-CE (JCBTD Test)",
    description: "Ảnh MRI thật từ tập Test (chưa từng huấn luyện) — U thần kinh đệm",
    lesionCenter: { x: 0.65, y: 0.38, r: 0.14 },
    dataUrl: "/samples/mri_glioma_test.png",
  },
  {
    id: "sample-meningioma",
    name: "MRI Meningioma",
    fileName: "mri_meningioma_test.png",
    expectedClass: "meningioma",
    modality: "T1-CE (JCBTD Test)",
    description: "Ảnh MRI thật từ tập Test (chưa từng huấn luyện) — U màng não",
    lesionCenter: { x: 0.31, y: 0.48, r: 0.12 },
    dataUrl: "/samples/mri_meningioma_test.png",
  },
  {
    id: "sample-pituitary",
    name: "MRI Pituitary",
    fileName: "mri_pituitary_test.png",
    expectedClass: "pituitary",
    modality: "T1-CE (JCBTD Test)",
    description: "Ảnh MRI thật từ tập Test (chưa từng huấn luyện) — U tuyến yên",
    lesionCenter: { x: 0.5, y: 0.56, r: 0.1 },
    dataUrl: "/samples/mri_pituitary_test.png",
  },
];
