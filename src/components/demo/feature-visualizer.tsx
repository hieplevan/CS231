"use client";

import * as React from "react";
import { type FeatureType } from "@/lib/models-config";
import { cn } from "@/lib/utils";

interface FeatureVisualizerProps {
  imageSrc: string;
  feature: FeatureType;
  viewMode: "original" | "feature" | "heatmap";
  heatmapFocus?: { x: number; y: number; r: number };
  className?: string;
}

function interpolateColormap(
  t: number,
  stops: [number, number, number][]
): [number, number, number] {
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const c0 = stops[idx];
  const c1 = stops[idx + 1];
  return [
    Math.round(c0[0] + (c1[0] - c0[0]) * frac),
    Math.round(c0[1] + (c1[1] - c0[1]) * frac),
    Math.round(c0[2] + (c1[2] - c0[2]) * frac),
  ];
}

const VIRIDIS_STOPS: [number, number, number][] = [
  [68, 1, 84],
  [59, 82, 139],
  [33, 145, 140],
  [94, 201, 98],
  [253, 231, 37],
];

const MAGMA_STOPS: [number, number, number][] = [
  [0, 0, 4],
  [59, 15, 112],
  [140, 41, 129],
  [222, 73, 104],
  [254, 159, 109],
  [252, 253, 191],
];

function drawDashedGrid4x4(ctx: CanvasRenderingContext2D, size: number) {
  ctx.save();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
  ctx.lineWidth = 1.25;
  ctx.setLineDash([5, 4]);
  for (let g = 1; g < 4; g++) {
    const pos = (size / 4) * g;
    ctx.beginPath();
    ctx.moveTo(pos, 0);
    ctx.lineTo(pos, size);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, pos);
    ctx.lineTo(size, pos);
    ctx.stroke();
  }
  ctx.restore();
}

export function FeatureVisualizer({
  imageSrc,
  feature,
  viewMode,
  heatmapFocus = { x: 0.6, y: 0.4, r: 0.16 },
  className,
}: FeatureVisualizerProps) {
  const canvasRef = React.useRef<HTMLCanvasElement | null>(null);

  React.useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !imageSrc) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const size = 224;
      canvas.width = size;
      canvas.height = size;
      ctx.clearRect(0, 0, size, size);
      ctx.drawImage(img, 0, 0, size, size);

      if (viewMode === "original" || (viewMode === "feature" && feature === "original")) {
        return;
      }

      if (viewMode === "heatmap") {
        // Draw smooth Grad-CAM style attention overlay
        const cx = heatmapFocus.x * size;
        const cy = heatmapFocus.y * size;
        const radius = heatmapFocus.r * size * 1.9;

        const grad = ctx.createRadialGradient(cx, cy, radius * 0.08, cx, cy, radius);
        grad.addColorStop(0, "rgba(239, 68, 68, 0.78)");
        grad.addColorStop(0.38, "rgba(245, 158, 11, 0.52)");
        grad.addColorStop(0.7, "rgba(34, 197, 94, 0.25)");
        grad.addColorStop(1, "rgba(59, 130, 246, 0)");

        ctx.save();
        ctx.globalCompositeOperation = "screen";
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, size, size);
        ctx.restore();

        // Draw subtle dashed ROI ring
        ctx.save();
        ctx.strokeStyle = "rgba(248, 113, 113, 0.85)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.arc(cx, cy, heatmapFocus.r * size * 1.1, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
        return;
      }

      // Chuyển về ảnh xám chuẩn 224x224 [0..255] khớp preprocess_gray
      const imgData = ctx.getImageData(0, 0, size, size);
      const src = imgData.data;
      const gray = new Float32Array(size * size);

      for (let i = 0; i < size * size; i++) {
        const r = src[i * 4];
        const g = src[i * 4 + 1];
        const b = src[i * 4 + 2];
        gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      }

      const out = ctx.createImageData(size, size);
      const dst = out.data;

      if (feature === "lbp") {
        // Uniform LBP (P=8, R=1) giống skimage.feature.local_binary_pattern(..., method='uniform')
        // 8 điểm lân cận theo chiều kim đồng hồ quanh tâm
        const offsets = [
          [1, 0], [1, -1], [0, -1], [-1, -1],
          [-1, 0], [-1, 1], [0, 1], [1, 1],
        ];
        for (let y = 0; y < size; y++) {
          for (let x = 0; x < size; x++) {
            const idx = (y * size + x) * 4;
            if (x === 0 || y === 0 || x === size - 1 || y === size - 1) {
              dst[idx] = 0;
              dst[idx + 1] = 0;
              dst[idx + 2] = 0;
              dst[idx + 3] = 255;
              continue;
            }
            const center = gray[y * size + x];
            const bits = new Uint8Array(8);
            let ones = 0;
            for (let b = 0; b < 8; b++) {
              const nx = x + offsets[b][0];
              const ny = y + offsets[b][1];
              const bit = gray[ny * size + nx] >= center ? 1 : 0;
              bits[b] = bit;
              ones += bit;
            }
            let transitions = 0;
            for (let b = 0; b < 8; b++) {
              if (bits[b] !== bits[(b + 1) % 8]) transitions++;
            }
            // Uniform pattern: 0..8, Non-uniform: 9 -> cmap='viridis' giống notebook
            const uniformCode = transitions <= 2 ? ones : 9;
            const [r, g, b] = interpolateColormap(uniformCode / 9, VIRIDIS_STOPS);
            dst[idx] = r;
            dst[idx + 1] = g;
            dst[idx + 2] = b;
            dst[idx + 3] = 255;
          }
        }
        ctx.putImageData(out, 0, 0);
        drawDashedGrid4x4(ctx, size);
        return;
      }

      if (feature === "intensity") {
        // Grayscale Intensity (4x4 Grid, 16 bins): lượng tử hóa 16 mức sáng + cmap='magma'
        for (let i = 0; i < size * size; i++) {
          const norm = Math.min(0.9999, Math.max(0, gray[i] / 255));
          const bin = Math.floor(norm * 16);
          const [r, g, b] = interpolateColormap(bin / 15, MAGMA_STOPS);
          dst[i * 4] = r;
          dst[i * 4 + 1] = g;
          dst[i * 4 + 2] = b;
          dst[i * 4 + 3] = 255;
        }
        ctx.putImageData(out, 0, 0);
        drawDashedGrid4x4(ctx, size);
        return;
      }

      if (feature === "dwt_glcm") {
        // 2D Haar Wavelet (Level-1 Mosaic: LL1 | LH1 / HL1 | HH1) khớp brainknn.ipynb
        const half = size >> 1; // 112
        const nSub = half * half;
        const ll = new Float32Array(nSub);
        const lh = new Float32Array(nSub);
        const hl = new Float32Array(nSub);
        const hh = new Float32Array(nSub);

        let minLL = Infinity;
        let maxLL = -Infinity;
        let maxDet = 1e-6;

        for (let r = 0; r < half; r++) {
          const r0 = (r * 2) * size;
          const r1 = (r * 2 + 1) * size;
          for (let c = 0; c < half; c++) {
            const c0 = c * 2;
            const a = gray[r0 + c0];
            const b = gray[r0 + c0 + 1];
            const cVal = gray[r1 + c0];
            const d = gray[r1 + c0 + 1];
            const idx = r * half + c;

            const vLL = 0.5 * (a + b + cVal + d);
            const vLH = Math.abs(0.5 * ((a + b) - (cVal + d)));
            const vHL = Math.abs(0.5 * ((a - b) + (cVal - d)));
            const vHH = Math.abs(0.5 * ((a - b) - (cVal - d)));

            ll[idx] = vLL;
            lh[idx] = vLH;
            hl[idx] = vHL;
            hh[idx] = vHH;

            if (vLL < minLL) minLL = vLL;
            if (vLL > maxLL) maxLL = vLL;
            if (vLH > maxDet) maxDet = vLH;
            if (vHL > maxDet) maxDet = vHL;
            if (vHH > maxDet) maxDet = vHH;
          }
        }

        const spanLL = maxLL - minLL + 1e-6;
        const detScale = maxDet * 0.45 + 1e-6;

        const putGray = (px: number, py: number, val01: number) => {
          const v = Math.round(Math.max(0, Math.min(1, val01)) * 255);
          const o = (py * size + px) * 4;
          dst[o] = v;
          dst[o + 1] = v;
          dst[o + 2] = v;
          dst[o + 3] = 255;
        };

        for (let r = 0; r < half; r++) {
          for (let c = 0; c < half; c++) {
            const idx = r * half + c;
            putGray(c, r, (ll[idx] - minLL) / spanLL);
            putGray(half + c, r, lh[idx] / detScale);
            putGray(c, half + r, hl[idx] / detScale);
            putGray(half + c, half + r, hh[idx] / detScale);
          }
        }

        ctx.putImageData(out, 0, 0);

        // Vẽ đường phân tách 4 băng tần Haar DWT và nhãn LL1 / LH1 / HL1 / HH1
        ctx.save();
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(half, 0);
        ctx.lineTo(half, size);
        ctx.moveTo(0, half);
        ctx.lineTo(size, half);
        ctx.stroke();

        ctx.fillStyle = "#facc15";
        ctx.font = "bold 11px monospace";
        ctx.fillText("LL1", 6, 15);
        ctx.fillText("LH1", half + 6, 15);
        ctx.fillText("HL1", 6, half + 15);
        ctx.fillText("HH1", half + 6, half + 15);
        ctx.restore();
        return;
      }

      // HOG chuẩn 224x224: transform_sqrt=True, pixels_per_cell=(16, 16) -> 14x14 ô, 9 hướng
      const sqrtImg = new Float32Array(size * size);
      for (let i = 0; i < size * size; i++) {
        sqrtImg[i] = Math.sqrt(Math.max(0, gray[i] / 255));
      }

      const gxArr = new Float32Array(size * size);
      const gyArr = new Float32Array(size * size);
      const magArr = new Float32Array(size * size);

      for (let y = 1; y < size - 1; y++) {
        for (let x = 1; x < size - 1; x++) {
          const idx = y * size + x;
          const gx = sqrtImg[y * size + (x + 1)] - sqrtImg[y * size + (x - 1)];
          const gy = sqrtImg[(y + 1) * size + x] - sqrtImg[(y - 1) * size + x];
          gxArr[idx] = gx;
          gyArr[idx] = gy;
          magArr[idx] = Math.hypot(gx, gy);
        }
      }

      // Nền tối để làm nổi bật các tia hướng HOG (giống skimage hog visualize=True)
      ctx.fillStyle = "#05070b";
      ctx.fillRect(0, 0, size, size);

      const cell = 16; // pixels_per_cell = (16, 16) => 14x14 = 196 ô
      const numBins = 9;
      const binHist = new Float32Array(numBins);

      ctx.save();
      for (let cy = 0; cy < size; cy += cell) {
        for (let cx = 0; cx < size; cx += cell) {
          binHist.fill(0);
          for (let dy = 0; dy < cell; dy++) {
            for (let dx = 0; dx < cell; dx++) {
              const idx = (cy + dy) * size + (cx + dx);
              const mag = magArr[idx];
              if (mag <= 1e-6) continue;
              // Unsigned orientation [0, pi)
              let angle = Math.atan2(gyArr[idx], gxArr[idx]);
              if (angle < 0) angle += Math.PI;
              const bin = Math.min(
                numBins - 1,
                Math.floor((angle / Math.PI) * numBins)
              );
              binHist[bin] += mag;
            }
          }

          const centerX = cx + cell / 2;
          const centerY = cy + cell / 2;
          const maxCellEnergy = Math.max(...binHist);
          if (maxCellEnergy < 1.2) continue;

          for (let b = 0; b < numBins; b++) {
            const energy = binHist[b];
            if (energy < 0.8) continue;
            // Tia vuông góc với gradient (chạy dọc theo đường biên)
            const orientAngle = ((b + 0.5) / numBins) * Math.PI + Math.PI / 2;
            const alpha = Math.min(1, energy / 18);
            const len = cell * 0.45;
            ctx.strokeStyle = `rgba(224, 242, 254, ${alpha.toFixed(2)})`;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(
              centerX - Math.cos(orientAngle) * len,
              centerY - Math.sin(orientAngle) * len
            );
            ctx.lineTo(
              centerX + Math.cos(orientAngle) * len,
              centerY + Math.sin(orientAngle) * len
            );
            ctx.stroke();
          }
        }
      }
      ctx.restore();
    };
    img.src = imageSrc;
  }, [imageSrc, feature, viewMode, heatmapFocus]);

  return (
    <canvas
      ref={canvasRef}
      className={cn(
        "h-full w-full rounded-lg bg-zinc-950 object-contain",
        className
      )}
    />
  );
}
