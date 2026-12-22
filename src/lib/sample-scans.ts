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

function buildBrainSvgDataUrl(opts: {
  lesion?: { cx: number; cy: number; rx: number; ry: number; intensity: string };
  seedOffset?: number;
}) {
  const { lesion, seedOffset = 0 } = opts;
  const lesionMarkup = lesion
    ? `
      <ellipse cx="${lesion.cx}" cy="${lesion.cy}" rx="${lesion.rx + 12}" ry="${lesion.ry + 12}" fill="url(#edema)" opacity="0.55" />
      <ellipse cx="${lesion.cx}" cy="${lesion.cy}" rx="${lesion.rx}" ry="${lesion.ry}" fill="${lesion.intensity}" opacity="0.92" />
      <ellipse cx="${lesion.cx - 3}" cy="${lesion.cy - 2}" rx="${Math.max(4, lesion.rx * 0.45)}" ry="${Math.max(4, lesion.ry * 0.45)}" fill="#f8fafc" opacity="0.8" />
    `
    : "";

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256">
    <defs>
      <radialGradient id="bg" cx="50%" cy="50%" r="55%">
        <stop offset="0%" stop-color="#141820"/>
        <stop offset="100%" stop-color="#05070a"/>
      </radialGradient>
      <radialGradient id="brainTissue" cx="48%" cy="48%" r="50%">
        <stop offset="0%" stop-color="#8b95a5"/>
        <stop offset="65%" stop-color="#5a6373"/>
        <stop offset="92%" stop-color="#303642"/>
        <stop offset="100%" stop-color="#1a1f28"/>
      </radialGradient>
      <radialGradient id="edema" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stop-color="#e2e8f0" stop-opacity="0.9"/>
        <stop offset="100%" stop-color="#64748b" stop-opacity="0"/>
      </radialGradient>
    </defs>
    <rect width="256" height="256" fill="url(#bg)"/>
    <!-- Outer skull -->
    <ellipse cx="128" cy="128" rx="96" ry="110" fill="none" stroke="#cfd8e3" stroke-width="7" opacity="0.88"/>
    <ellipse cx="128" cy="128" rx="88" ry="102" fill="#0d1117"/>
    <!-- Brain parenchyma -->
    <ellipse cx="128" cy="128" rx="82" ry="95" fill="url(#brainTissue)"/>
    <!-- Sulci / cortical folds -->
    <g stroke="#222731" stroke-width="3.2" fill="none" stroke-linecap="round" opacity="0.72">
      <path d="M128 36 L128 220"/>
      <path d="M72 ${78 + seedOffset} Q95 90 112 82"/>
      <path d="M62 ${114 - seedOffset} Q88 122 108 112"/>
      <path d="M68 ${155 + seedOffset} Q94 148 114 162"/>
      <path d="M84 188 Q105 178 120 192"/>
      <path d="M184 ${78 - seedOffset} Q161 90 144 82"/>
      <path d="M194 ${114 + seedOffset} Q168 122 148 112"/>
      <path d="M188 ${155 - seedOffset} Q162 148 142 162"/>
      <path d="M172 188 Q151 178 136 192"/>
    </g>
    <!-- Ventricles -->
    <path d="M124 98 C108 92, 102 122, 114 146 C119 135, 123 125, 124 114 Z" fill="#131720" opacity="0.9"/>
    <path d="M132 98 C148 92, 154 122, 142 146 C137 135, 133 125, 132 114 Z" fill="#131720" opacity="0.9"/>
    <!-- Lesion if present -->
    ${lesionMarkup}
    <!-- Subtle MRI scan lines -->
    <g stroke="#ffffff" stroke-opacity="0.03" stroke-width="1">
      <line x1="0" y1="64" x2="256" y2="64"/>
      <line x1="0" y1="128" x2="256" y2="128"/>
      <line x1="0" y1="192" x2="256" y2="192"/>
    </g>
  </svg>`;

  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

export const SAMPLE_BRAIN_SCANS: SampleBrainScan[] = [
  {
    id: "sample-glioma",
    name: "MRI Glioma",
    fileName: "mri_glioma_axial_01.png",
    expectedClass: "glioma",
    modality: "T1-weighted Contrast",
    description: "Vùng tăng tín hiệu bất thường ở thùy trán-đỉnh phải",
    lesionCenter: { x: 0.65, y: 0.38, r: 0.14 },
    dataUrl: buildBrainSvgDataUrl({
      lesion: { cx: 166, cy: 96, rx: 22, ry: 18, intensity: "#dbeafe" },
      seedOffset: 2,
    }),
  },
  {
    id: "sample-meningioma",
    name: "MRI Meningioma",
    fileName: "mri_meningioma_axial_02.png",
    expectedClass: "meningioma",
    modality: "T1-weighted FLAIR",
    description: "Khối tròn ranh giới rõ sát màng não bán cầu trái",
    lesionCenter: { x: 0.31, y: 0.48, r: 0.12 },
    dataUrl: buildBrainSvgDataUrl({
      lesion: { cx: 80, cy: 124, rx: 18, ry: 20, intensity: "#e2e8f0" },
      seedOffset: -3,
    }),
  },
  {
    id: "sample-pituitary",
    name: "MRI Pituitary",
    fileName: "mri_pituitary_axial_03.png",
    expectedClass: "pituitary",
    modality: "T2-weighted Axial",
    description: "Tổn thương khu trú vùng trung tâm tuyến yên",
    lesionCenter: { x: 0.5, y: 0.56, r: 0.1 },
    dataUrl: buildBrainSvgDataUrl({
      lesion: { cx: 128, cy: 144, rx: 14, ry: 13, intensity: "#f1f5f9" },
      seedOffset: 1,
    }),
  },
];
