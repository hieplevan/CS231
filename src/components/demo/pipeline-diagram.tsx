"use client";

import { ArrowRight, Cpu, Layers, Sparkles, CheckCircle2, Image as ImageIcon } from "lucide-react";
import { FEATURE_OPTIONS, MODELS_CONFIG, type FeatureType, type ModelId } from "@/lib/models-config";
import { FeatureVisualizer } from "./feature-visualizer";

interface PipelineDiagramProps {
  modelId: ModelId;
  feature: FeatureType;
  imageSrc?: string;
  predictedLabel?: string;
  predictedColor?: string;
}

export function PipelineDiagram({
  modelId,
  feature,
  imageSrc,
  predictedLabel,
  predictedColor,
}: PipelineDiagramProps) {
  const model = MODELS_CONFIG[modelId];
  const feat = FEATURE_OPTIONS[feature];
  const ModelIcon = modelId === "svm" ? Cpu : modelId === "cnn-1" ? Layers : Sparkles;

  return (
    <div className="rounded-xl border border-border bg-muted/20 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 sm:flex-nowrap">
        {/* Step 1: MRI Input */}
        <div className="flex flex-col items-center gap-1.5 text-center min-w-[68px]">
          <div className="flex h-12 w-12 items-center justify-center overflow-hidden rounded-lg border border-border bg-zinc-950">
            {imageSrc ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={imageSrc}
                alt="MRI"
                className="h-full w-full object-contain"
              />
            ) : (
              <ImageIcon className="h-5 w-5 text-muted-foreground" />
            )}
          </div>
          <span className="text-[11px] font-medium text-muted-foreground">
            Ảnh MRI
          </span>
        </div>

        <ArrowRight className="h-4 w-4 shrink-0 text-muted-foreground/60" />

        {/* Step 2: Feature Map */}
        <div className="flex flex-col items-center gap-1.5 text-center min-w-[68px]">
          <div className="flex h-12 w-12 items-center justify-center overflow-hidden rounded-lg border border-border bg-zinc-950">
            {imageSrc ? (
              <FeatureVisualizer
                imageSrc={imageSrc}
                feature={feature}
                viewMode="feature"
              />
            ) : (
              <span className="text-xs font-bold text-primary">{feat.shortLabel}</span>
            )}
          </div>
          <span className="text-[11px] font-semibold text-foreground">
            {feat.shortLabel}
          </span>
        </div>

        <ArrowRight className="h-4 w-4 shrink-0 text-muted-foreground/60" />

        {/* Step 3: Model Block */}
        <div className="flex flex-col items-center gap-1.5 text-center min-w-[76px]">
          <div className="flex h-12 w-12 items-center justify-center rounded-lg border border-primary/30 bg-primary/10 text-primary">
            <ModelIcon className="h-5 w-5" />
          </div>
          <span className="text-[11px] font-semibold text-foreground">
            {model.shortName}
          </span>
        </div>

        <ArrowRight className="h-4 w-4 shrink-0 text-muted-foreground/60" />

        {/* Step 4: Output Class */}
        <div className="flex flex-col items-center gap-1.5 text-center min-w-[76px]">
          <div
            className="flex h-12 w-12 items-center justify-center rounded-lg border"
            style={{
              borderColor: predictedColor ? `${predictedColor}55` : undefined,
              backgroundColor: predictedColor ? `${predictedColor}18` : undefined,
            }}
          >
            <CheckCircle2
              className="h-5 w-5"
              style={{ color: predictedColor ?? "currentColor" }}
            />
          </div>
          <span className="max-w-[84px] truncate text-[11px] font-semibold text-foreground">
            {predictedLabel ?? "Kết quả"}
          </span>
        </div>
      </div>
    </div>
  );
}
