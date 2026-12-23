"use client";

import * as React from "react";
import {
  Play,
  Loader2,
  Upload,
  CheckCircle2,
  Clock,
  Cpu,
  Layers,
  Sparkles,
  SlidersHorizontal,
} from "lucide-react";
import {
  FEATURE_OPTIONS,
  MODELS_LIST,
  type BrainClassId,
  type FeatureType,
  type ModelId,
} from "@/lib/models-config";
import { SAMPLE_BRAIN_SCANS, type SampleBrainScan } from "@/lib/sample-scans";
import {
  runModelInference,
  type InferenceResult,
} from "@/lib/inference-service";
import { useDemoHistory } from "@/lib/history-store";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import { FeatureVisualizer } from "@/components/demo/feature-visualizer";

export default function CompareModelsPage() {
  const fileInputRef = React.useRef<HTMLInputElement | null>(null);
  const { modelParams } = useDemoHistory();
  const [selectedFile, setSelectedFile] = React.useState<File | null>(null);
  const [imagePreviewUrl, setImagePreviewUrl] = React.useState<string>(
    SAMPLE_BRAIN_SCANS[0].dataUrl
  );
  const [imageName, setImageName] = React.useState<string>(
    SAMPLE_BRAIN_SCANS[0].fileName
  );
  const [expectedHint, setExpectedHint] = React.useState<
    BrainClassId | undefined
  >(SAMPLE_BRAIN_SCANS[0].expectedClass);
  const [activeSampleId, setActiveSampleId] = React.useState<string | null>(
    SAMPLE_BRAIN_SCANS[0].id
  );
  const [feature, setFeature] = React.useState<FeatureType>("lbp");
  const [showConfigs, setShowConfigs] = React.useState(false);
  const [isRunning, setIsRunning] = React.useState(false);
  const [results, setResults] = React.useState<
    Partial<Record<ModelId, InferenceResult>>
  >({});

  const handleSelectSample = (sample: SampleBrainScan) => {
    setSelectedFile(null);
    setImagePreviewUrl(sample.dataUrl);
    setImageName(sample.fileName);
    setExpectedHint(sample.expectedClass);
    setActiveSampleId(sample.id);
    setResults({});
  };

  const handleFileChange = (file: File) => {
    if (!file.type.startsWith("image/")) return;
    setSelectedFile(file);
    setImagePreviewUrl(URL.createObjectURL(file));
    setImageName(file.name);
    setExpectedHint(undefined);
    setActiveSampleId(null);
    setResults({});
  };

  const handleRunAll = async () => {
    if (!imagePreviewUrl) return;
    setIsRunning(true);
    try {
      const outputs = await Promise.all(
        MODELS_LIST.map((m) =>
          runModelInference({
            modelId: m.id,
            feature,
            file: selectedFile,
            imageUrl: imagePreviewUrl,
            imageName,
            expectedHint,
            params: { ...modelParams[m.id] },
          })
        )
      );
      const next: Partial<Record<ModelId, InferenceResult>> = {};
      outputs.forEach((res) => {
        next[res.modelId] = res;
      });
      setResults(next);
    } finally {
      setIsRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-2xl font-bold tracking-tight">
          Đối chiếu mô hình
        </h1>
      </div>

      {/* Clean & Balanced Control Panel */}
      <Card>
        <CardContent className="p-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-center">
            {/* Left: Visual Previews */}
            <div className="flex items-center gap-4 lg:col-span-5">
              <div className="flex items-center gap-3 shrink-0">
                <div className="space-y-1 text-center">
                  <div className="h-28 w-28 overflow-hidden rounded-xl border border-border bg-zinc-950">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={imagePreviewUrl}
                      alt="Selected MRI"
                      className="h-full w-full object-contain"
                    />
                  </div>
                  <span className="block text-[11px] font-medium text-muted-foreground">
                    Ảnh gốc
                  </span>
                </div>

                <div className="space-y-1 text-center">
                  <div className="h-28 w-28 overflow-hidden rounded-xl border border-border bg-zinc-950">
                    <FeatureVisualizer
                      imageSrc={imagePreviewUrl}
                      feature={feature}
                      viewMode="feature"
                    />
                  </div>
                  <span className="block text-[11px] font-medium text-muted-foreground">
                    {FEATURE_OPTIONS[feature].shortLabel}
                  </span>
                </div>
              </div>

              <div className="min-w-0 flex-1 space-y-2">
                <p className="truncate text-sm font-semibold" title={imageName}>
                  {imageName}
                </p>
                <Button
                  variant="outline"
                  size="sm"
                  className="h-9 px-3.5 text-xs"
                  onClick={() => fileInputRef.current?.click()}
                >
                  <Upload className="h-3.5 w-3.5" />
                  Tải ảnh mới
                </Button>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleFileChange(f);
                  }}
                />
              </div>
            </div>

            {/* Middle: Sample & Feature Controls */}
            <div className="space-y-4 lg:col-span-4 lg:border-l lg:border-border lg:pl-6">
              <div className="space-y-1.5">
                <span className="text-xs font-semibold text-muted-foreground">
                  Ảnh mẫu
                </span>
                <div className="flex flex-wrap gap-1.5">
                  {SAMPLE_BRAIN_SCANS.map((s) => (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => handleSelectSample(s)}
                      className={cn(
                        "rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer",
                        activeSampleId === s.id
                          ? "border-primary bg-primary text-primary-foreground"
                          : "border-border bg-background hover:bg-muted"
                      )}
                    >
                      {s.expectedClass.charAt(0).toUpperCase() +
                        s.expectedClass.slice(1)}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <span className="text-xs font-semibold text-muted-foreground">
                  Feature
                </span>
                <div className="flex flex-wrap gap-1.5">
                  {(["lbp", "hog", "intensity"] as const).map((f) => (
                    <button
                      key={f}
                      type="button"
                      onClick={() => {
                        setFeature(f);
                        setResults({});
                      }}
                      className={cn(
                        "rounded-lg border px-3 py-1.5 text-xs font-semibold transition-colors cursor-pointer",
                        feature === f
                          ? "border-primary bg-primary/10 text-primary ring-1 ring-primary"
                          : "border-border bg-background hover:bg-muted"
                      )}
                    >
                      {FEATURE_OPTIONS[f].shortLabel}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Right: Clean Action Button */}
            <div className="flex lg:col-span-3 lg:justify-end">
              <Button
                size="sm"
                className="h-10 w-full px-5 text-xs font-semibold lg:w-auto"
                disabled={isRunning}
                onClick={handleRunAll}
              >
                {isRunning ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Đang chạy...
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" />
                    Chạy đối chiếu
                  </>
                )}
              </Button>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* 3 Side-by-Side Result Cards */}
      <div className="space-y-3">
        <div className="flex justify-end">
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setShowConfigs((v) => !v)}
            className="h-8 px-2.5 text-xs text-muted-foreground"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            {showConfigs ? "Ẩn cấu hình" : "Hiện cấu hình"}
          </Button>
        </div>

        <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
        {MODELS_LIST.map((model) => {
          const res = results[model.id];
          const Icon =
            model.id === "svm" ? Cpu : model.id === "cnn-1" ? Layers : Sparkles;

          return (
            <Card key={model.id} className="flex flex-col">
              <CardHeader className="pb-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-primary/10 text-primary">
                      <Icon className="h-4.5 w-4.5" />
                    </div>
                    <CardTitle className="text-lg font-bold">
                      {model.name}
                    </CardTitle>
                  </div>
                  <Badge variant="outline" className="text-xs px-2.5 py-0.5">
                    {FEATURE_OPTIONS[feature].shortLabel}
                  </Badge>
                </div>
                {showConfigs && (
                  <p className="mt-2 font-mono text-xs text-muted-foreground">
                    {model.id === "svm"
                      ? `${modelParams.svm.kernel.toUpperCase()} • C=${modelParams.svm.C.toFixed(1)} • HOG ${modelParams.svm.hog_cell_size}`
                      : `${modelParams[model.id].input_size} • Thresh ${modelParams[model.id].confidence_threshold}%`}
                  </p>
                )}
              </CardHeader>
              <CardContent className="flex-1 space-y-4">
                {res ? (
                  <>
                    <div className="rounded-xl border border-border bg-muted/30 p-4">
                      <div className="flex items-center justify-between">
                        <Badge variant="success" className="text-[11px]">
                          <CheckCircle2 className="h-3 w-3" />
                          Dự đoán
                        </Badge>
                        <span className="flex items-center gap-1 text-xs text-muted-foreground">
                          <Clock className="h-3 w-3" />
                          {res.inferenceTimeMs} ms
                        </span>
                      </div>
                      <p className="mt-2.5 text-lg font-bold">
                        {res.predictedClass.viLabel}
                      </p>
                    </div>

                    <div className="space-y-2.5">
                      {res.probabilities.map((p, pIdx) => (
                        <div key={p.id} className="space-y-1">
                          <div className="flex justify-between text-xs">
                            <span
                              className={
                                pIdx === 0
                                  ? "font-semibold text-foreground"
                                  : "text-muted-foreground"
                              }
                            >
                              {p.label}
                            </span>
                            <span className="font-mono font-semibold">
                              {p.probability.toFixed(1)}%
                            </span>
                          </div>
                          <Progress
                            value={p.probability}
                            indicatorClassName={
                              pIdx === 0 ? "bg-primary" : "bg-muted-foreground/35"
                            }
                          />
                        </div>
                      ))}
                    </div>
                  </>
                ) : (
                  <div className="flex h-48 flex-col items-center justify-center rounded-xl border border-dashed border-border text-center p-4">
                    <p className="text-xs font-medium text-muted-foreground">
                      Nhấn &ldquo;Chạy đối chiếu&rdquo; để xem kết quả
                    </p>
                  </div>
                )}
              </CardContent>
            </Card>
          );
        })}
        </div>
      </div>
    </div>
  );
}
