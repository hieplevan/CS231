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

function hsvToRgb(h: number, s: number, v: number): [number, number, number] {
  const c = v * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = v - c;
  let r = 0,
    g = 0,
    b = 0;
  if (h < 60) [r, g, b] = [c, x, 0];
  else if (h < 120) [r, g, b] = [x, c, 0];
  else if (h < 180) [r, g, b] = [0, c, x];
  else if (h < 240) [r, g, b] = [0, x, c];
  else if (h < 300) [r, g, b] = [x, 0, c];
  else [r, g, b] = [c, 0, x];
  return [
    Math.round((r + m) * 255),
    Math.round((g + m) * 255),
    Math.round((b + m) * 255),
  ];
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
      const size = 256;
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

      // Feature Visualization (HOG, HSV, or HOG+HSV)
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

      if (feature === "hsv") {
        for (let i = 0; i < size * size; i++) {
          const val = gray[i] / 255;
          if (val < 0.07) {
            dst[i * 4] = 8;
            dst[i * 4 + 1] = 10;
            dst[i * 4 + 2] = 16;
            dst[i * 4 + 3] = 255;
            continue;
          }
          const hue = (1 - val) * 255; // Blue (low) -> Cyan -> Green -> Yellow -> Red (high)
          const sat = 0.85;
          const v = Math.min(1, 0.25 + val * 0.9);
          const [r, g, b] = hsvToRgb(hue, sat, v);
          dst[i * 4] = r;
          dst[i * 4 + 1] = g;
          dst[i * 4 + 2] = b;
          dst[i * 4 + 3] = 255;
        }
        ctx.putImageData(out, 0, 0);
        return;
      }

      // Compute Sobel gradients for HOG / HOG+HSV
      const gxArr = new Float32Array(size * size);
      const gyArr = new Float32Array(size * size);
      const magArr = new Float32Array(size * size);

      for (let y = 1; y < size - 1; y++) {
        for (let x = 1; x < size - 1; x++) {
          const idx = y * size + x;
          const gx =
            -gray[(y - 1) * size + (x - 1)] +
            gray[(y - 1) * size + (x + 1)] -
            2 * gray[y * size + (x - 1)] +
            2 * gray[y * size + (x + 1)] -
            gray[(y + 1) * size + (x - 1)] +
            gray[(y + 1) * size + (x + 1)];
          const gy =
            -gray[(y - 1) * size + (x - 1)] -
            2 * gray[(y - 1) * size + x] -
            gray[(y - 1) * size + (x + 1)] +
            gray[(y + 1) * size + (x - 1)] +
            2 * gray[(y + 1) * size + x] +
            gray[(y + 1) * size + (x + 1)];
          gxArr[idx] = gx;
          gyArr[idx] = gy;
          magArr[idx] = Math.hypot(gx, gy);
        }
      }

      for (let i = 0; i < size * size; i++) {
        const mag = Math.min(255, magArr[i] * 0.75);
        if (feature === "hog") {
          dst[i * 4] = Math.round(mag * 0.22);
          dst[i * 4 + 1] = Math.round(mag * 0.85);
          dst[i * 4 + 2] = Math.round(mag * 1.0);
          dst[i * 4 + 3] = 255;
        } else if (feature === "clahe_sobel") {
          // Pseudo-RGB Early Fusion preview: R=Grayscale, G=contrast-boosted, B=Sobel edge
          const gNorm = gray[i] / 255;
          const boosted = Math.min(255, Math.round(Math.pow(gNorm, 0.75) * 255));
          dst[i * 4] = Math.round(gray[i]);
          dst[i * 4 + 1] = boosted;
          dst[i * 4 + 2] = Math.round(mag);
          dst[i * 4 + 3] = 255;
        } else {
          // hog_hsv hybrid background
          const val = gray[i] / 255;
          const hue = (1 - val) * 240;
          const [r, g, b] = hsvToRgb(hue, 0.7, Math.min(1, 0.2 + val * 0.65));
          dst[i * 4] = Math.min(255, Math.round(r * 0.65 + mag * 0.45));
          dst[i * 4 + 1] = Math.min(255, Math.round(g * 0.65 + mag * 0.45));
          dst[i * 4 + 2] = Math.min(255, Math.round(b * 0.65 + mag * 0.45));
          dst[i * 4 + 3] = 255;
        }
      }
      ctx.putImageData(out, 0, 0);

      if (feature === "clahe_sobel") {
        return;
      }

      // Draw HOG cell orientation lines
      const cell = 12;
      ctx.save();
      ctx.strokeStyle =
        feature === "hog"
          ? "rgba(56, 189, 248, 0.85)"
          : "rgba(255, 255, 255, 0.8)";
      ctx.lineWidth = 1;
      for (let cy = cell / 2; cy < size; cy += cell) {
        for (let cx = cell / 2; cx < size; cx += cell) {
          let sumGx = 0;
          let sumGy = 0;
          let sumMag = 0;
          for (let dy = -3; dy <= 3; dy++) {
            for (let dx = -3; dx <= 3; dx++) {
              const px = Math.min(size - 1, Math.max(0, Math.floor(cx + dx)));
              const py = Math.min(size - 1, Math.max(0, Math.floor(cy + dy)));
              const idx = py * size + px;
              sumGx += gxArr[idx];
              sumGy += gyArr[idx];
              sumMag += magArr[idx];
            }
          }
          const avgMag = sumMag / 49;
          if (avgMag > 32) {
            const angle = Math.atan2(sumGy, sumGx) + Math.PI / 2;
            const len = Math.min(cell * 0.46, (avgMag / 220) * (cell * 0.5));
            ctx.beginPath();
            ctx.moveTo(cx - Math.cos(angle) * len, cy - Math.sin(angle) * len);
            ctx.lineTo(cx + Math.cos(angle) * len, cy + Math.sin(angle) * len);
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
