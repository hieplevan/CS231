"use client";

import * as React from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  Upload,
  Image as ImageIcon,
  Play,
  Loader2,
  RotateCcw,
  SlidersHorizontal,
  CheckCircle2,
  Clock,
  Layers,
  Sparkles,
  Cpu,
  Eye,
  Activity,
  Info,
  X,
  FolderUp,
  Check,
  AlertCircle,
} from "lucide-react";
import {
  BRAIN_CLASSES,
  FEATURE_OPTIONS,
  MODELS_CONFIG,
  MODELS_LIST,
  type BrainClassId,
  type FeatureType,
  type ModelId,
} from "@/lib/models-config";
import { SAMPLE_BRAIN_SCANS, type SampleBrainScan } from "@/lib/sample-scans";
import {
  inferLabelFromFilename,
  runBatchInference,
  runModelInference,
  type BatchEvaluationResult,
  type BatchTestInputItem,
  type InferenceResult,
} from "@/lib/inference-service";
import {
  createThumbnailDataUrl,
  useDemoHistory,
} from "@/lib/history-store";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Progress } from "@/components/ui/progress";
import { FeatureVisualizer } from "./feature-visualizer";
import { ConfusionMatrix } from "./confusion-matrix";

interface ModelWorkspaceProps {
  modelId: ModelId;
}

export function ModelWorkspace({ modelId }: ModelWorkspaceProps) {
  const model = MODELS_CONFIG[modelId];
  const fileInputRef = React.useRef<HTMLInputElement | null>(null);
  const batchInputRef = React.useRef<HTMLInputElement | null>(null);
  const searchParams = useSearchParams();
  const historyId = searchParams.get("history");
  const featureParam = searchParams.get("feature") as FeatureType | null;
  const {
    addHistoryItem,
    getHistoryItem,
    saveBatchResult,
    batchResults,
    modelParams,
    updateModelParams,
  } = useDemoHistory();

  // Mode: single image vs batch test set
  const [testMode, setTestMode] = React.useState<"single" | "batch">("single");

  // Image state (default to first sample so user immediately sees rich UI, or can clear/upload)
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
  const [isDragging, setIsDragging] = React.useState(false);

  // Feature & Hyperparams state (synced via HistoryProvider)
  const [selectedFeature, setSelectedFeature] = React.useState<FeatureType>(
    model.defaultFeature
  );
  const [runAllFeatures, setRunAllFeatures] = React.useState<boolean>(false);
  const [showHyperparams, setShowHyperparams] = React.useState<boolean>(false);

  const svmKernel = modelParams.svm.kernel;
  const svmC = modelParams.svm.C;
  const hogCellSize = modelParams.svm.hog_cell_size;
  const hsvBins = modelParams.svm.hsv_bins;

  const cnnState = modelId === "svm" ? modelParams["cnn-1"] : modelParams[modelId];
  const cnnInputSize = cnnState.input_size;
  const confidenceThreshold = cnnState.confidence_threshold;
  const showGradCam = cnnState.grad_cam;

  const setSvmKernel = (kernel: "rbf" | "linear" | "poly") =>
    updateModelParams("svm", { kernel });
  const setSvmC = (C: number) => updateModelParams("svm", { C });
  const setHogCellSize = (hog_cell_size: string) =>
    updateModelParams("svm", { hog_cell_size });
  const setHsvBins = (hsv_bins: string) =>
    updateModelParams("svm", { hsv_bins });
  const setCnnInputSize = (input_size: string) => {
    if (modelId !== "svm") updateModelParams(modelId, { input_size });
  };
  const setConfidenceThreshold = (confidence_threshold: number) => {
    if (modelId !== "svm") updateModelParams(modelId, { confidence_threshold });
  };
  const setShowGradCam = (grad_cam: boolean) => {
    if (modelId !== "svm") updateModelParams(modelId, { grad_cam });
  };

  // Inference state
  const [isRunning, setIsRunning] = React.useState(false);
  const [errorMessage, setErrorMessage] = React.useState<string | null>(null);
  const [result, setResult] = React.useState<InferenceResult | null>(null);
  const [allFeatureResults, setAllFeatureResults] = React.useState<
    InferenceResult[]
  >([]);
  const [inspectTab, setInspectTab] = React.useState<string>("feature");

  // Batch test set state
  const [batchItems, setBatchItems] = React.useState<BatchTestInputItem[]>([]);
  const [batchResult, setBatchResult] =
    React.useState<BatchEvaluationResult | null>(null);
  const [allBatchResults, setAllBatchResults] = React.useState<
    BatchEvaluationResult[]
  >([]);

  // Sync feature from URL query ?feature=hog|hsv|...
  React.useEffect(() => {
    if (featureParam && model.supportedFeatures.includes(featureParam)) {
      setSelectedFeature(featureParam);
      setResult(null);
    } else {
      setSelectedFeature(model.defaultFeature);
    }
  }, [featureParam, model.supportedFeatures, model.defaultFeature]);

  // Load saved batch result for this model if available
  React.useEffect(() => {
    if (batchResults[modelId] && !batchResult) {
      setBatchResult(batchResults[modelId] ?? null);
    }
  }, [batchResults, modelId, batchResult]);

  // Restore saved run when user clicks an item in Demo History (only once per historyId)
  const appliedHistoryIdRef = React.useRef<string | null>(null);
  React.useEffect(() => {
    if (!historyId) {
      appliedHistoryIdRef.current = null;
      return;
    }
    if (appliedHistoryIdRef.current === historyId) return;
    const saved = getHistoryItem(historyId);
    if (saved && saved.modelId === modelId) {
      appliedHistoryIdRef.current = historyId;
      setSelectedFeature(saved.feature);
      if (saved.kind === "batch" && saved.batchResult) {
        setTestMode("batch");
        setBatchResult(saved.batchResult);
      } else if (saved.result) {
        setTestMode("single");
        setSelectedFile(null);
        setImagePreviewUrl(saved.thumbnailUrl ?? "");
        setImageName(saved.imageName ?? "mri.png");
        setResult(saved.result);
        setActiveSampleId(null);
        setInspectTab(saved.modelId === "cnn-2" ? "feature" : saved.feature === "original" ? "heatmap" : "feature");
      }
    }
  }, [historyId, modelId, getHistoryItem]);

  const handleFileSelected = (file: File) => {
    const isImg =
      file.type.startsWith("image/") ||
      /\.(png|jpe?g|webp|bmp|gif)$/i.test(file.name);
    if (!isImg) return;
    const objectUrl = URL.createObjectURL(file);
    setSelectedFile(file);
    setImagePreviewUrl(objectUrl);
    setImageName(file.name);
    setExpectedHint(undefined);
    setActiveSampleId(null);
    setResult(null);
    setAllFeatureResults([]);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleSelectSample = (sample: SampleBrainScan) => {
    setSelectedFile(null);
    setImagePreviewUrl(sample.dataUrl);
    setImageName(sample.fileName);
    setExpectedHint(sample.expectedClass);
    setActiveSampleId(sample.id);
    setResult(null);
    setAllFeatureResults([]);
    // Tải file PNG thật của ảnh mẫu để FastAPI chạy inference thật
    fetch(sample.dataUrl)
      .then((r) => r.blob())
      .then((blob) => {
        setSelectedFile(new File([blob], sample.fileName, { type: "image/png" }));
      })
      .catch(() => {});
  };

  const handleClearImage = () => {
    setSelectedFile(null);
    setImagePreviewUrl("");
    setImageName("");
    setExpectedHint(undefined);
    setActiveSampleId(null);
    setResult(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleBatchFilesSelected = (files: FileList | File[]) => {
    const valid = Array.from(files).filter((f) => f.type.startsWith("image/"));
    if (valid.length === 0) return;
    const mapped: BatchTestInputItem[] = valid.map((f, idx) => ({
      id: `batch-${Date.now()}-${idx}`,
      name: f.name,
      previewUrl: URL.createObjectURL(f),
      file: f,
      groundTruth: inferLabelFromFilename(f.name),
    }));
    setBatchItems(mapped);
    setBatchResult(null);
  };

  const handleLoadSampleBatch = () => {
    const generated: BatchTestInputItem[] = Array.from({ length: 12 }, (_, i) => {
      const base = SAMPLE_BRAIN_SCANS[i % SAMPLE_BRAIN_SCANS.length];
      return {
        id: `sample-batch-${i}`,
        name: `test_${base.expectedClass}_${String(i + 1).padStart(2, "0")}.png`,
        previewUrl: base.dataUrl,
        groundTruth: base.expectedClass,
      };
    });
    setBatchItems(generated);
    setBatchResult(null);
  };

  const handleUpdateGroundTruth = (id: string, gt: BrainClassId) => {
    setBatchItems((prev) =>
      prev.map((it) => (it.id === id ? { ...it, groundTruth: gt } : it))
    );
  };

  const handleRunBatch = async () => {
    if (batchItems.length === 0) return;
    setIsRunning(true);
    setErrorMessage(null);
    try {
      if (runAllFeatures) {
        const list = await Promise.all(
          model.supportedFeatures.map((feat) =>
            runBatchInference(modelId, feat, batchItems)
          )
        );
        setAllBatchResults(list);
        setBatchResult(null);
        const best = [...list].sort((a, b) => b.accuracy - a.accuracy)[0];
        if (best) {
          saveBatchResult(best);
          addHistoryItem({
            id: `batch-all-${Date.now()}`,
            kind: "batch",
            modelId,
            feature: best.feature,
            title: `Tập Test (${best.totalImages} ảnh • All)`,
            subtitle: `${model.shortName} • Best ${best.featureLabel} (${best.accuracy}%)`,
            dotColor: "#10b981",
            batchResult: best,
            createdAt: best.timestamp,
          });
        }
        return;
      }

      const res = await runBatchInference(modelId, selectedFeature, batchItems);
      setBatchResult(res);
      setAllBatchResults([]);
      saveBatchResult(res);
      addHistoryItem({
        id: `batch-${Date.now()}`,
        kind: "batch",
        modelId,
        feature: selectedFeature,
        title: `Tập Test (${res.totalImages} ảnh)`,
        subtitle: `${model.shortName} • ${res.featureLabel} • Acc ${res.accuracy}%`,
        dotColor: "#10b981",
        batchResult: res,
        createdAt: res.timestamp,
      });
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Đã xảy ra lỗi khi chạy đánh giá."
      );
    } finally {
      setIsRunning(false);
    }
  };

  const handleRunInference = async () => {
    if (!imagePreviewUrl) return;
    setIsRunning(true);
    setErrorMessage(null);
    try {
      const params: Record<string, string | number | boolean> =
        modelId === "svm"
          ? {
              kernel: svmKernel,
              C: svmC,
              hog_cell_size: hogCellSize,
              hsv_bins: hsvBins,
            }
          : {
              input_size: cnnInputSize,
              confidence_threshold: confidenceThreshold,
              grad_cam: showGradCam,
            };

      if (runAllFeatures) {
        const resultsList = await Promise.all(
          model.supportedFeatures.map((feat) =>
            runModelInference({
              modelId,
              feature: feat,
              file: selectedFile,
              imageUrl: imagePreviewUrl,
              imageName: imageName || "uploaded_mri.png",
              expectedHint,
              params,
            })
          )
        );
        setAllFeatureResults(resultsList);
        setResult(null);

        const thumbnailUrl = await createThumbnailDataUrl(imagePreviewUrl);
        const best = [...resultsList].sort(
          (a, b) => b.predictedClass.probability - a.predictedClass.probability
        )[0];
        if (best) {
          addHistoryItem({
            id: `all-${Date.now()}`,
            kind: "single",
            modelId,
            feature: best.feature,
            title: `${best.predictedClass.label} (All Features)`,
            subtitle: `${model.shortName} • ${resultsList.length} features`,
            dotColor: best.predictedClass.color,
            imageName: imageName || "uploaded_mri.png",
            thumbnailUrl,
            result: best,
            createdAt: best.timestamp,
          });
        }
        return;
      }

      const res = await runModelInference({
        modelId,
        feature: selectedFeature,
        file: selectedFile,
        imageUrl: imagePreviewUrl,
        imageName: imageName || "uploaded_mri.png",
        expectedHint,
        params,
      });
      setResult(res);
      setAllFeatureResults([]);
      setInspectTab(modelId === "cnn-2" ? "feature" : selectedFeature === "original" ? "heatmap" : "feature");

      const thumbnailUrl = await createThumbnailDataUrl(imagePreviewUrl);
      addHistoryItem({
        id: res.id,
        kind: "single",
        modelId,
        feature: selectedFeature,
        title: res.predictedClass.label,
        subtitle: `${model.shortName} • ${res.featureLabel} • ${res.predictedClass.probability.toFixed(0)}%`,
        dotColor: res.predictedClass.color,
        imageName: imageName || "uploaded_mri.png",
        thumbnailUrl,
        result: res,
        createdAt: res.timestamp,
      });
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Đã xảy ra lỗi khi chạy suy luận."
      );
    } finally {
      setIsRunning(false);
    }
  };

  const ModelIcon =
    modelId === "svm" ? Cpu : modelId === "cnn-1" ? Layers : Sparkles;

  return (
    <div className="space-y-6">
      {/* Top Header & Quick Model Switcher */}
      <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-primary/10 text-primary">
            <ModelIcon className="h-5.5 w-5.5" />
          </div>
          <h1 className="text-2xl font-bold tracking-tight">{model.name}</h1>
        </div>

        {/* Quick 3-Model Switcher Pills */}
        <div className="inline-flex rounded-lg border border-border bg-muted/60 p-1 self-start">
          {MODELS_LIST.map((m) => {
            const active = m.id === modelId;
            return (
              <Link
                key={m.id}
                href={m.route}
                className={cn(
                  "rounded-md px-3.5 py-1.5 text-xs font-medium transition-all",
                  active
                    ? "bg-background text-foreground shadow-xs"
                    : "text-muted-foreground hover:text-foreground"
                )}
              >
                {m.shortName}
              </Link>
            );
          })}
        </div>
      </div>

      {/* Main 2-Column Workspace */}
      {errorMessage && (
        <div className="rounded-xl border border-destructive/40 bg-destructive/10 px-4 py-3 text-sm text-destructive">
          <strong>Lỗi:</strong> {errorMessage}
        </div>
      )}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* LEFT COLUMN: Input + Feature Selection + Parameters */}
        <div className="space-y-6 xl:col-span-5">
          {/* Card 1: Image Upload / Batch Test Upload */}
          <Card>
            <CardHeader className="pb-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <CardTitle className="text-lg">
                  {testMode === "single"
                    ? "1. Chọn ảnh MRI não"
                    : "1. Tải tập ảnh Test"}
                </CardTitle>
                <div className="inline-flex rounded-lg border border-border bg-muted/60 p-0.5">
                  <button
                    type="button"
                    onClick={() => setTestMode("single")}
                    className={cn(
                      "rounded-md px-2.5 py-1 text-xs font-medium transition-all cursor-pointer",
                      testMode === "single"
                        ? "bg-background text-foreground shadow-2xs"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    Test 1 ảnh
                  </button>
                  <button
                    type="button"
                    onClick={() => setTestMode("batch")}
                    className={cn(
                      "rounded-md px-2.5 py-1 text-xs font-medium transition-all cursor-pointer",
                      testMode === "batch"
                        ? "bg-background text-foreground shadow-2xs"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    Test cả tập
                  </button>
                </div>
              </div>
            </CardHeader>
            <CardContent className="space-y-4">
              {testMode === "single" ? (
                <>
                  {/* Dropzone / Preview */}
                  <div
                    onDragOver={(e) => {
                      e.preventDefault();
                      setIsDragging(true);
                    }}
                    onDragLeave={() => setIsDragging(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setIsDragging(false);
                      const dropped = e.dataTransfer.files?.[0];
                      if (dropped) handleFileSelected(dropped);
                    }}
                    onClick={() => fileInputRef.current?.click()}
                    className={cn(
                      "group relative flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-4 transition-all",
                      isDragging
                        ? "border-primary bg-primary/5"
                        : "border-border hover:border-primary/50 hover:bg-muted/40"
                    )}
                  >
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="image/*"
                      className="hidden"
                      onClick={(e) => e.stopPropagation()}
                      onChange={(e) => {
                        const file = e.target.files?.[0];
                        if (file) handleFileSelected(file);
                        e.target.value = "";
                      }}
                    />

                    {imagePreviewUrl ? (
                      <div className="flex w-full items-center gap-4">
                        <div className="relative h-28 w-28 shrink-0 overflow-hidden rounded-lg border border-border bg-zinc-950">
                          {/* eslint-disable-next-line @next/next/no-img-element */}
                          <img
                            src={imagePreviewUrl}
                            alt="Brain MRI preview"
                            className="h-full w-full object-contain"
                          />
                        </div>
                        <div className="min-w-0 flex-1 space-y-1.5">
                          <p className="truncate text-base font-medium">
                            {imageName}
                          </p>
                          <p className="text-sm text-muted-foreground">
                            {selectedFile
                              ? `${(selectedFile.size / 1024).toFixed(1)} KB`
                              : "Ảnh MRI mẫu"}
                          </p>
                          <span className="inline-flex items-center gap-1.5 text-sm font-medium text-primary group-hover:underline">
                            <Upload className="h-3.5 w-3.5" />
                            Đổi ảnh khác
                          </span>
                        </div>
                      </div>
                    ) : (
                      <div className="flex flex-col items-center py-6 text-center">
                        <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-full bg-muted text-muted-foreground">
                          <Upload className="h-5 w-5" />
                        </div>
                        <p className="text-sm font-medium">
                          Kéo thả ảnh MRI não vào đây
                        </p>
                        <p className="mt-1 text-xs text-muted-foreground">
                          PNG, JPG, JPEG, WEBP
                        </p>
                      </div>
                    )}
                  </div>

                  {/* Sample MRI Selector */}
                  <div className="space-y-2.5">
                    <div className="flex items-center justify-between">
                      <p className="text-sm font-medium text-muted-foreground">
                        Hoặc chọn ảnh mẫu:
                      </p>
                      {imagePreviewUrl && (
                        <button
                          type="button"
                          onClick={handleClearImage}
                          className="inline-flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground cursor-pointer"
                        >
                          <X className="h-3.5 w-3.5" />
                          Xóa ảnh
                        </button>
                      )}
                    </div>
                    <div className="grid grid-cols-3 gap-2.5">
                      {SAMPLE_BRAIN_SCANS.map((sample) => {
                        const isSelected = activeSampleId === sample.id;
                        return (
                          <button
                            key={sample.id}
                            type="button"
                            onClick={() => handleSelectSample(sample)}
                            className={cn(
                              "group flex flex-col items-center gap-1.5 rounded-lg border p-2 text-left transition-all cursor-pointer",
                              isSelected
                                ? "border-primary bg-primary/5 ring-1 ring-primary"
                                : "border-border hover:border-primary/40 hover:bg-muted/40"
                            )}
                          >
                            <div className="aspect-square w-full overflow-hidden rounded-md bg-zinc-950">
                              {/* eslint-disable-next-line @next/next/no-img-element */}
                              <img
                                src={sample.dataUrl}
                                alt={sample.name}
                                className="h-full w-full object-cover"
                              />
                            </div>
                            <span className="w-full truncate text-center text-xs font-medium">
                              {sample.expectedClass.charAt(0).toUpperCase() +
                                sample.expectedClass.slice(1)}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </>
              ) : (
                /* Batch Test Upload */
                <div className="space-y-3">
                  <div
                    onDragOver={(e) => {
                      e.preventDefault();
                      setIsDragging(true);
                    }}
                    onDragLeave={() => setIsDragging(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setIsDragging(false);
                      if (e.dataTransfer.files?.length) {
                        handleBatchFilesSelected(e.dataTransfer.files);
                      }
                    }}
                    onClick={() => batchInputRef.current?.click()}
                    className={cn(
                      "flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-5 text-center transition-all",
                      isDragging
                        ? "border-primary bg-primary/5"
                        : "border-border hover:border-primary/50 hover:bg-muted/40"
                    )}
                  >
                    <input
                      ref={batchInputRef}
                      type="file"
                      multiple
                      accept="image/*"
                      className="hidden"
                      onChange={(e) => {
                        if (e.target.files?.length) {
                          handleBatchFilesSelected(e.target.files);
                        }
                      }}
                    />
                    <div className="mb-2 flex h-11 w-11 items-center justify-center rounded-full bg-muted text-muted-foreground">
                      <FolderUp className="h-5 w-5" />
                    </div>
                    <p className="text-sm font-semibold">
                      Chọn nhiều ảnh để tạo tập Test
                    </p>
                    <p className="mt-1 text-xs text-muted-foreground">
                      Tự nhận diện nhãn từ tên file (glioma, meningioma, pituitary)
                    </p>
                  </div>

                  <div className="flex items-center justify-between gap-2">
                    <Button
                      variant="outline"
                      size="sm"
                      className="w-full"
                      onClick={handleLoadSampleBatch}
                    >
                      Dùng tập test mẫu (12 ảnh)
                    </Button>
                    {batchItems.length > 0 && (
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => {
                          setBatchItems([]);
                          setBatchResult(null);
                        }}
                      >
                        Xóa
                      </Button>
                    )}
                  </div>

                  {batchItems.length > 0 && (
                    <div className="max-h-52 overflow-y-auto rounded-lg border border-border divide-y divide-border">
                      {batchItems.map((it) => (
                        <div
                          key={it.id}
                          className="flex items-center justify-between gap-2 px-3 py-2 text-xs"
                        >
                          <div className="flex min-w-0 items-center gap-2">
                            <div className="h-8 w-8 shrink-0 overflow-hidden rounded bg-zinc-950">
                              {/* eslint-disable-next-line @next/next/no-img-element */}
                              <img
                                src={it.previewUrl}
                                alt={it.name}
                                className="h-full w-full object-cover"
                              />
                            </div>
                            <span className="truncate font-medium">
                              {it.name}
                            </span>
                          </div>
                          <select
                            value={it.groundTruth}
                            onChange={(e) =>
                              handleUpdateGroundTruth(
                                it.id,
                                e.target.value as BrainClassId
                              )
                            }
                            className="h-7 rounded border border-input bg-background px-1.5 text-xs"
                          >
                            {BRAIN_CLASSES.map((c) => (
                              <option key={c.id} value={c.id}>
                                {c.id}
                              </option>
                            ))}
                          </select>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </CardContent>
          </Card>

          {/* Card 2: Feature Selection (fixed summary for single-feature models like cnn-2) */}
          <Card>
            <CardHeader className="pb-2.5">
              <div className="flex items-center justify-between gap-2">
                <CardTitle className="text-lg">
                  {model.supportedFeatures.length === 1
                    ? "2. Đặc trưng đầu vào (Cố định)"
                    : "2. Chọn Feature"}
                </CardTitle>
                {model.supportedFeatures.length > 1 && (
                  <button
                    type="button"
                    onClick={() => {
                      setRunAllFeatures((prev) => !prev);
                      setResult(null);
                      setAllFeatureResults([]);
                      setAllBatchResults([]);
                    }}
                    className={cn(
                      "rounded-lg border px-3 py-1 text-xs font-bold transition-all cursor-pointer",
                      runAllFeatures
                        ? "border-primary bg-primary text-primary-foreground shadow-xs"
                        : "border-primary/40 bg-primary/10 text-primary hover:bg-primary hover:text-primary-foreground"
                    )}
                  >
                    {runAllFeatures ? "✓ Tất cả Feature" : "Chọn tất cả Feature"}
                  </button>
                )}
              </div>
            </CardHeader>
            <CardContent className="space-y-3">
              {model.supportedFeatures.length === 1 ? (
                <div className="rounded-lg border border-primary/30 bg-primary/5 p-3 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold">
                      {FEATURE_OPTIONS[model.defaultFeature].label}
                    </span>
                    <span className="shrink-0 rounded bg-primary px-1.5 py-0.5 text-[10px] font-medium text-primary-foreground">
                      {FEATURE_OPTIONS[model.defaultFeature].badge}
                    </span>
                  </div>
                  {modelId === "cnn-2" ? (
                    <p className="text-xs text-muted-foreground">
                      Kênh 0: <strong>Ảnh xám</strong> · Kênh 1: <strong>CLAHE</strong> · Kênh 2: <strong>Sobel</strong>
                    </p>
                  ) : (
                    <p className="text-xs text-muted-foreground">
                      Brain ROI (Otsu) · <strong>LL4 (196d)</strong> · <strong>DWT Detail (180d)</strong> · <strong>GLCM 2×2 (50d)</strong>
                    </p>
                  )}
                  <p className="font-mono text-xs text-muted-foreground">
                    {FEATURE_OPTIONS[model.defaultFeature].vectorDim}
                  </p>
                </div>
              ) : (
                <div className="grid grid-cols-2 gap-2">
                  {model.supportedFeatures.map((featId) => {
                    const feat = FEATURE_OPTIONS[featId];
                    const active = runAllFeatures || selectedFeature === featId;
                    return (
                      <button
                        key={featId}
                        type="button"
                        onClick={() => {
                          setRunAllFeatures(false);
                          setSelectedFeature(featId);
                          setResult(null);
                          setAllFeatureResults([]);
                        }}
                        className={cn(
                          "flex flex-col items-start rounded-lg border px-3 py-2.5 text-left transition-all cursor-pointer",
                          active
                            ? "border-primary bg-primary/5 ring-1 ring-primary"
                            : "border-border hover:border-primary/40 hover:bg-muted/40"
                        )}
                      >
                        <div className="flex w-full items-center justify-between gap-1.5">
                          <span className="text-sm font-semibold">
                            {feat.shortLabel}
                          </span>
                          <span
                            className={cn(
                              "rounded px-1.5 py-0.5 text-[10px] font-medium",
                              active
                                ? "bg-primary text-primary-foreground"
                                : "bg-muted text-muted-foreground"
                            )}
                          >
                            {feat.badge}
                          </span>
                        </div>
                        <p className="mt-1 truncate w-full text-xs text-muted-foreground">
                          {feat.vectorDim}
                        </p>
                      </button>
                    );
                  })}
                </div>
              )}

              {/* Live Feature Preview Strip */}
              {imagePreviewUrl && !runAllFeatures && modelId !== "cnn-2" && (
                <div className="flex items-center gap-3 rounded-lg border border-border bg-muted/30 p-2">
                  <div className="h-12 w-12 shrink-0 overflow-hidden rounded-md border border-border">
                    <FeatureVisualizer
                      imageSrc={imagePreviewUrl}
                      feature={selectedFeature}
                      viewMode="feature"
                    />
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-xs font-medium">
                      {FEATURE_OPTIONS[selectedFeature].label}
                    </p>
                    <p className="text-xs text-muted-foreground font-mono">
                      {FEATURE_OPTIONS[selectedFeature].vectorDim}
                    </p>
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          {/* Card 3: Model Hyperparameters (Hidden by default, toggleable) & Run CTA */}
          <Card>
            <CardHeader className="pb-3">
              <div className="flex items-center justify-between gap-2">
                <CardTitle className="flex items-center gap-2 text-lg">
                  <SlidersHorizontal className="h-4.5 w-4.5 text-muted-foreground" />
                  3. Chạy mô hình
                </CardTitle>
                <button
                  type="button"
                  onClick={() => setShowHyperparams((v) => !v)}
                  className="rounded-md border border-border bg-muted/40 px-2.5 py-1 text-xs font-medium text-muted-foreground hover:bg-muted hover:text-foreground transition-colors cursor-pointer"
                >
                  {showHyperparams ? "Ẩn cấu hình" : "Cấu hình tham số"}
                </button>
              </div>
            </CardHeader>
            <CardContent className="space-y-4">
              {showHyperparams && (modelId === "svm" ? (
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div className="space-y-1.5">
                    <label className="text-xs font-medium text-muted-foreground">
                      SVM Kernel
                    </label>
                    <div className="grid grid-cols-3 gap-1.5">
                      {(["rbf", "linear", "poly"] as const).map((k) => (
                        <button
                          key={k}
                          type="button"
                          onClick={() => setSvmKernel(k)}
                          className={cn(
                            "rounded-md border px-2 py-1.5 text-xs font-medium uppercase transition-colors cursor-pointer",
                            svmKernel === k
                              ? "border-primary bg-primary text-primary-foreground"
                              : "border-border bg-background hover:bg-muted"
                          )}
                        >
                          {k}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-muted-foreground">
                        Tham số C
                      </span>
                      <span className="font-mono font-semibold">{svmC.toFixed(1)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={10}
                      step={0.1}
                      value={svmC}
                      onChange={(e) => setSvmC(Number(e.target.value))}
                      className="w-full accent-primary cursor-pointer"
                    />
                  </div>

                  {selectedFeature === "hog" && (
                    <div className="space-y-1.5">
                      <label className="text-xs font-medium text-muted-foreground">
                        HOG Cell Size
                      </label>
                      <select
                        value={hogCellSize}
                        onChange={(e) => setHogCellSize(e.target.value)}
                        className="h-9 w-full rounded-md border border-input bg-background px-2.5 text-xs"
                      >
                        <option value="8x8">8 × 8 pixels (Chi tiết)</option>
                        <option value="16x16">16 × 16 pixels (Nhanh)</option>
                      </select>
                    </div>
                  )}

                  {selectedFeature === "intensity" && (
                    <div className="space-y-1.5">
                      <label className="text-xs font-medium text-muted-foreground">
                        Intensity Grid &amp; Histogram Bins
                      </label>
                      <select
                        value={hsvBins}
                        onChange={(e) => setHsvBins(e.target.value)}
                        className="h-9 w-full rounded-md border border-input bg-background px-2.5 text-xs"
                      >
                        <option value="8x8x8">4 × 4 Grid, 16 bins (288 dims)</option>
                      </select>
                    </div>
                  )}
                </div>
              ) : modelId === "cnn-1" ? (
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div className="rounded-lg border border-border bg-muted/30 px-3 py-2">
                    <p className="text-[11px] font-medium text-muted-foreground">
                      Tiền xử lý Brain ROI
                    </p>
                    <p className="mt-0.5 font-mono text-xs font-semibold">
                      Otsu + Pad 4% → 224 × 224 px
                    </p>
                  </div>
                  <div className="rounded-lg border border-border bg-muted/30 px-3 py-2">
                    <p className="text-[11px] font-medium text-muted-foreground">
                      Chuẩn hóa &amp; Giảm chiều
                    </p>
                    <p className="mt-0.5 font-mono text-xs font-semibold">
                      StandardScaler + L2 (1,1,1) + PCA(128)
                    </p>
                  </div>
                  <div className="rounded-lg border border-border bg-muted/30 px-3 py-2">
                    <p className="text-[11px] font-medium text-muted-foreground">
                      Bộ phân loại k-NN
                    </p>
                    <p className="mt-0.5 font-mono text-xs font-semibold">
                      k = 11 · Manhattan · Uniform
                    </p>
                  </div>
                  <div className="rounded-lg border border-border bg-muted/30 px-3 py-2">
                    <p className="text-[11px] font-medium text-muted-foreground">
                      Hiệu chỉnh lệch lớp
                    </p>
                    <p className="mt-0.5 font-mono text-xs font-semibold">
                      Train Prior Adjustment (α = 1.0)
                    </p>
                  </div>
                </div>
              ) : (
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div className="space-y-1.5">
                    <label className="text-xs font-medium text-muted-foreground">
                      Kích thước đầu vào (Input Size)
                    </label>
                    <select
                      value={cnnInputSize}
                      onChange={(e) => setCnnInputSize(e.target.value)}
                      className="h-9 w-full rounded-md border border-input bg-background px-2.5 text-xs"
                    >
                      <option value="224x224">224 × 224 px (Tiêu chuẩn)</option>
                      <option value="128x128">128 × 128 px (Nhanh)</option>
                      <option value="256x256">256 × 256 px (Độ phân giải cao)</option>
                    </select>
                  </div>

                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-muted-foreground">
                        Ngưỡng tự tin (Threshold)
                      </span>
                      <span className="font-mono font-semibold">
                        {confidenceThreshold}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={50}
                      max={95}
                      step={5}
                      value={confidenceThreshold}
                      onChange={(e) =>
                        setConfidenceThreshold(Number(e.target.value))
                      }
                      className="w-full accent-primary cursor-pointer"
                    />
                  </div>

                  <label className="flex items-center gap-2 text-xs font-medium sm:col-span-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={showGradCam}
                      onChange={(e) => setShowGradCam(e.target.checked)}
                      className="h-4 w-4 rounded border-input accent-primary"
                    />
                    Hiển thị bản đồ chú ý Grad-CAM trên vùng nghi ngờ tổn thương
                  </label>
                </div>
              ))}

              <div className="flex items-center gap-2 pt-1">
                {testMode === "single" ? (
                  <>
                    <Button
                      size="lg"
                      className="flex-1"
                      disabled={!imagePreviewUrl || isRunning}
                      onClick={handleRunInference}
                    >
                      {isRunning ? (
                        <>
                          <Loader2 className="h-4 w-4 animate-spin" />
                          Đang dự đoán...
                        </>
                      ) : (
                        <>
                          <Play className="h-4 w-4" />
                          Chạy dự đoán ({model.shortName})
                        </>
                      )}
                    </Button>
                    {result && (
                      <Button
                        variant="outline"
                        size="lg"
                        onClick={() => setResult(null)}
                        title="Đặt lại kết quả"
                      >
                        <RotateCcw className="h-4 w-4" />
                      </Button>
                    )}
                  </>
                ) : (
                  <Button
                    size="lg"
                    className="flex-1"
                    disabled={batchItems.length === 0 || isRunning}
                    onClick={handleRunBatch}
                  >
                    {isRunning ? (
                      <>
                        <Loader2 className="h-4 w-4 animate-spin" />
                        Đang chạy trên {batchItems.length} ảnh...
                      </>
                    ) : (
                      <>
                        <Play className="h-4 w-4" />
                        Chạy tập Test ({batchItems.length} ảnh)
                      </>
                    )}
                  </Button>
                )}
              </div>
            </CardContent>
          </Card>
        </div>

        {/* RIGHT COLUMN: Results & Visual Inspection */}
        <div className="space-y-6 xl:col-span-7">
          {testMode === "batch" ? (
            allBatchResults.length > 0 ? (
              <div className="space-y-6">
                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-lg">
                      Kết quả từng Feature trên tập Test ({allBatchResults[0].totalImages} ảnh)
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                      {allBatchResults.map((bRes) => (
                        <div
                          key={bRes.feature}
                          className="rounded-xl border border-border bg-muted/20 p-4 space-y-3"
                        >
                          <div className="flex items-center justify-between">
                            <span className="rounded-lg bg-primary/10 px-2.5 py-1 text-sm font-bold text-primary">
                              {bRes.featureLabel}
                            </span>
                            <span className="text-xs font-medium text-muted-foreground">
                              {bRes.correctCount}/{bRes.totalImages} đúng
                            </span>
                          </div>
                          <div className="grid grid-cols-2 gap-2">
                            <div className="rounded-lg border border-border bg-background p-2.5">
                              <span className="text-xs font-medium text-muted-foreground">
                                Accuracy
                              </span>
                              <p className="text-xl font-semibold tabular-nums text-foreground">
                                {bRes.accuracy}%
                              </p>
                            </div>
                            <div className="rounded-lg border border-border bg-background p-2.5">
                              <span className="text-xs font-medium text-muted-foreground">
                                F1-Score
                              </span>
                              <p className="text-xl font-semibold tabular-nums text-foreground">
                                {bRes.f1Score}%
                              </p>
                            </div>
                            <div className="rounded-lg border border-border bg-background p-2.5">
                              <span className="text-xs font-medium text-muted-foreground">
                                Precision
                              </span>
                              <p className="text-lg font-semibold tabular-nums text-foreground">
                                {bRes.precision}%
                              </p>
                            </div>
                            <div className="rounded-lg border border-border bg-background p-2.5">
                              <span className="text-xs font-medium text-muted-foreground">
                                Recall
                              </span>
                              <p className="text-lg font-semibold tabular-nums text-foreground">
                                {bRes.recall}%
                              </p>
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  </CardContent>
                </Card>

                {/* Confusion Matrix of top feature */}
                {(() => {
                  const best = [...allBatchResults].sort(
                    (a, b) => b.accuracy - a.accuracy
                  )[0];
                  return (
                    <Card>
                      <CardHeader className="pb-3">
                        <div className="flex items-center justify-between">
                          <CardTitle className="text-lg">
                            Ma trận nhầm lẫn ({best.featureLabel})
                          </CardTitle>
                          <Badge variant="success">Best Accuracy: {best.accuracy}%</Badge>
                        </div>
                      </CardHeader>
                      <CardContent>
                        <ConfusionMatrix matrix={best.confusionMatrix} />
                      </CardContent>
                    </Card>
                  );
                })()}
              </div>
            ) : batchResult ? (
              <div className="space-y-6">
                {/* Batch Test Metrics - Clean Neutral */}
                <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                  <Card>
                    <CardContent className="p-4">
                      <span className="text-xs font-medium text-muted-foreground">
                        Accuracy
                      </span>
                      <p className="mt-1 text-3xl font-semibold tabular-nums tracking-tight text-foreground">
                        {batchResult.accuracy}%
                      </p>
                      <p className="mt-0.5 text-xs text-muted-foreground">
                        {batchResult.correctCount}/{batchResult.totalImages} ảnh đúng
                      </p>
                    </CardContent>
                  </Card>
                  <Card>
                    <CardContent className="p-4">
                      <span className="text-xs font-medium text-muted-foreground">
                        Precision
                      </span>
                      <p className="mt-1 text-3xl font-semibold tabular-nums tracking-tight text-foreground">
                        {batchResult.precision}%
                      </p>
                    </CardContent>
                  </Card>
                  <Card>
                    <CardContent className="p-4">
                      <span className="text-xs font-medium text-muted-foreground">
                        Recall
                      </span>
                      <p className="mt-1 text-3xl font-semibold tabular-nums tracking-tight text-foreground">
                        {batchResult.recall}%
                      </p>
                    </CardContent>
                  </Card>
                  <Card>
                    <CardContent className="p-4">
                      <span className="text-xs font-medium text-muted-foreground">
                        F1-Score
                      </span>
                      <p className="mt-1 text-3xl font-semibold tabular-nums tracking-tight text-foreground">
                        {batchResult.f1Score}%
                      </p>
                    </CardContent>
                  </Card>
                </div>

                {/* Confusion Matrix */}
                <Card>
                  <CardHeader className="pb-3">
                    <div className="flex items-center justify-between">
                      <CardTitle className="text-lg">
                        Ma trận nhầm lẫn (Confusion Matrix)
                      </CardTitle>
                      <Badge variant="outline">
                        {batchResult.modelName} • {batchResult.featureLabel}
                      </Badge>
                    </div>
                  </CardHeader>
                  <CardContent>
                    <ConfusionMatrix matrix={batchResult.confusionMatrix} />
                  </CardContent>
                </Card>

                {/* Per-Image Predictions Table */}
                <Card>
                  <CardHeader className="pb-3">
                    <CardTitle className="text-base">
                      Chi tiết dự đoán ({batchResult.totalImages} ảnh)
                    </CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="max-h-72 overflow-y-auto rounded-lg border border-border divide-y divide-border">
                      {batchResult.rows.map((r) => (
                        <div
                          key={r.id}
                          className="flex items-center justify-between gap-3 px-3 py-2 text-xs"
                        >
                          <span className="truncate font-medium flex-1">
                            {r.name}
                          </span>
                          <span className="text-muted-foreground">
                            Thực tế: <strong>{r.groundTruth}</strong>
                          </span>
                          <span className="text-foreground">
                            Dự đoán: <strong>{r.predicted}</strong> ({r.confidence}%)
                          </span>
                          {r.correct ? (
                            <Check className="h-4 w-4 shrink-0 text-emerald-500" />
                          ) : (
                            <AlertCircle className="h-4 w-4 shrink-0 text-rose-500" />
                          )}
                        </div>
                      ))}
                    </div>
                  </CardContent>
                </Card>
              </div>
            ) : (
              <Card className="flex min-h-[540px] flex-col items-center justify-center p-8 text-center">
                <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-muted text-muted-foreground">
                  <FolderUp className="h-6 w-6" />
                </div>
                <p className="text-base font-semibold">
                  Chưa chạy đánh giá tập Test
                </p>
                <p className="mt-1 max-w-sm text-xs text-muted-foreground">
                  Tải nhiều ảnh hoặc bấm &ldquo;Dùng tập test mẫu (12 ảnh)&rdquo; rồi chạy để xem Ma trận nhầm lẫn và Accuracy / Precision / Recall / F1-Score.
                </p>
              </Card>
            )
          ) : allFeatureResults.length > 0 ? (
            <div className="space-y-6">
              <Card>
                <CardHeader className="pb-3">
                  <div className="flex items-center justify-between">
                    <CardTitle className="text-lg">
                      Kết quả theo từng Feature ({model.shortName})
                    </CardTitle>
                    <Badge variant="outline">{imageName}</Badge>
                  </div>
                </CardHeader>
                <CardContent>
                  <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                    {allFeatureResults.map((fRes) => (
                      <div
                        key={fRes.feature}
                        className="rounded-xl border border-border bg-muted/20 p-4 space-y-3"
                      >
                        <div className="flex items-center gap-3">
                          <div className="h-14 w-14 shrink-0 overflow-hidden rounded-lg border border-border bg-zinc-950">
                            <FeatureVisualizer
                              imageSrc={imagePreviewUrl}
                              feature={fRes.feature}
                              viewMode="feature"
                            />
                          </div>
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center justify-between gap-2">
                              <span className="rounded bg-primary/15 px-2 py-0.5 text-xs font-bold text-primary">
                                {fRes.featureLabel}
                              </span>
                              <span className="flex items-center gap-1 text-xs text-muted-foreground">
                                <Clock className="h-3 w-3" />
                                {fRes.inferenceTimeMs} ms
                              </span>
                            </div>
                            <p className="mt-1 truncate text-base font-bold">
                              {fRes.predictedClass.viLabel}
                            </p>
                            <p className="text-sm font-semibold tabular-nums text-emerald-600 dark:text-emerald-400">
                              {fRes.predictedClass.probability.toFixed(1)}%
                            </p>
                          </div>
                        </div>

                        <div className="space-y-2 pt-1 border-t border-border">
                          {fRes.probabilities.map((p, idx) => (
                            <div key={p.id} className="space-y-1">
                              <div className="flex justify-between text-xs">
                                <span
                                  className={
                                    idx === 0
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
                                  idx === 0
                                    ? "bg-primary"
                                    : "bg-muted-foreground/35"
                                }
                              />
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </CardContent>
              </Card>
            </div>
          ) : !result ? (
            <Card className="flex min-h-[540px] flex-col justify-between">
              <CardHeader>
                <CardTitle className="text-base">
                  Kết quả dự đoán & Trực quan hóa
                </CardTitle>
                <CardDescription>
                  Kết quả phân loại, phân bố xác suất và bản đồ đặc trưng sẽ hiển thị tại đây
                </CardDescription>
              </CardHeader>
              <CardContent className="flex flex-1 flex-col items-center justify-center py-10 text-center">
                {imagePreviewUrl ? (
                  modelId === "cnn-2" ? (
                    <div className="w-full max-w-xl space-y-5">
                      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                        <div className="space-y-1.5">
                          <div className="aspect-square overflow-hidden rounded-xl border border-border bg-zinc-950 p-1">
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img
                              src={imagePreviewUrl}
                              alt="Original MRI"
                              className="h-full w-full rounded-lg object-contain"
                            />
                          </div>
                          <p className="text-xs text-muted-foreground">Ảnh MRI gốc</p>
                        </div>

                        <div className="flex flex-col justify-between rounded-xl border border-border bg-muted/30 p-3.5 text-left">
                          <div className="space-y-3">
                            <div className="flex items-center justify-between gap-2">
                              <p className="text-xs font-semibold text-foreground">
                                Pipeline 3 kênh đầu vào
                              </p>
                              <span className="shrink-0 rounded bg-primary/10 px-1.5 py-0.5 font-mono text-[10px] font-medium text-primary">
                                224×224×3
                              </span>
                            </div>

                            <div className="space-y-2 text-xs">
                              <div className="rounded-lg border border-border/80 bg-background/80 px-2.5 py-2">
                                <p className="font-medium text-foreground">
                                  Kênh 0 — Ảnh xám chuẩn hóa
                                </p>
                                <p className="mt-0.5 text-[11px] text-muted-foreground">
                                  phân vị [1%, 99.5%] trên vùng não
                                </p>
                              </div>
                              <div className="rounded-lg border border-border/80 bg-background/80 px-2.5 py-2">
                                <p className="font-medium text-foreground">
                                  Kênh 1 — CLAHE
                                </p>
                                <p className="mt-0.5 text-[11px] text-muted-foreground">
                                  lưới 8×8, clip=2.0 (rõ lõi khối u)
                                </p>
                              </div>
                              <div className="rounded-lg border border-border/80 bg-background/80 px-2.5 py-2">
                                <p className="font-medium text-foreground">
                                  Kênh 2 — Sobel Edge
                                </p>
                                <p className="mt-0.5 text-[11px] text-muted-foreground">
                                  Gaussian 3×3 + biên khối u
                                </p>
                              </div>
                            </div>
                          </div>

                          <div className="mt-3 rounded-lg bg-primary/10 px-2.5 py-1.5 text-center font-mono text-[11px] font-medium text-primary">
                            → ResNet-18 (Pretrained) → 3 lớp u não
                          </div>
                        </div>
                      </div>

                      <div className="rounded-lg border border-dashed border-border bg-muted/30 p-3 text-xs text-muted-foreground">
                        Nhấn nút{" "}
                        <span className="font-semibold text-foreground">
                          &ldquo;Chạy dự đoán ({model.shortName})&rdquo;
                        </span>{" "}
                        bên trái để trích xuất 3 kênh thật từ OpenCV và xem kết quả phân loại.
                      </div>
                    </div>
                  ) : (
                    <div className="w-full max-w-md space-y-5">
                      <div className="grid grid-cols-2 gap-3">
                        <div className="space-y-1.5">
                          <div className="aspect-square overflow-hidden rounded-xl border border-border bg-zinc-950 p-1">
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img
                              src={imagePreviewUrl}
                              alt="Original MRI"
                              className="h-full w-full rounded-lg object-contain"
                            />
                          </div>
                          <p className="text-xs text-muted-foreground">Ảnh MRI gốc</p>
                        </div>
                        <div className="space-y-1.5">
                          <div className="aspect-square overflow-hidden rounded-xl border border-border bg-zinc-950 p-1">
                            <FeatureVisualizer
                              imageSrc={imagePreviewUrl}
                              feature={selectedFeature}
                              viewMode="feature"
                            />
                          </div>
                          <p className="text-xs text-muted-foreground">
                            Xem trước: {FEATURE_OPTIONS[selectedFeature].shortLabel}
                          </p>
                        </div>
                      </div>

                      <div className="rounded-lg border border-dashed border-border bg-muted/30 p-3 text-xs text-muted-foreground">
                        Nhấn nút{" "}
                        <span className="font-semibold text-foreground">
                          &ldquo;Chạy dự đoán ({model.shortName})&rdquo;
                        </span>{" "}
                        bên trái để xem kết quả phân loại chi tiết.
                      </div>
                    </div>
                  )
                ) : (
                  <div className="space-y-3">
                    <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-muted text-muted-foreground">
                      <ImageIcon className="h-6 w-6" />
                    </div>
                    <p className="text-sm font-medium">Chưa có ảnh MRI nào được chọn</p>
                    <p className="max-w-xs text-xs text-muted-foreground">
                      Hãy tải lên một ảnh MRI não hoặc chọn ảnh mẫu ở cột bên trái để bắt đầu demo.
                    </p>
                  </div>
                )}
              </CardContent>
            </Card>
          ) : (
            <>
              {/* Diagnosis Banner Card */}
              <Card className="overflow-hidden border-primary/20">
                <div className="flex flex-col gap-4 p-5 sm:flex-row sm:items-center sm:justify-between">
                  <div className="space-y-1.5">
                    <div className="flex items-center gap-2">
                      <Badge variant="success">
                        <CheckCircle2 className="h-3 w-3" />
                        Dự đoán hoàn tất
                      </Badge>
                      <Badge variant="outline">
                        Feature: {result.featureLabel}
                      </Badge>
                    </div>
                    <h2 className="text-2xl font-bold tracking-tight">
                      {result.predictedClass.viLabel}
                    </h2>
                    <p className="text-xs text-muted-foreground">
                      Nhãn tiếng Anh: {result.predictedClass.label} • Thời điểm:{" "}
                      {result.timestamp}
                    </p>
                  </div>

                  <div className="flex items-center gap-5 rounded-xl border border-border bg-muted/40 px-4 py-3">
                    <div>
                      <p className="text-[11px] font-medium uppercase text-muted-foreground">
                        Độ tự tin
                      </p>
                      <p className="text-2xl font-bold tracking-tight text-emerald-600 dark:text-emerald-400">
                        {result.predictedClass.probability.toFixed(1)}%
                      </p>
                    </div>
                    <div className="h-9 w-px bg-border" />
                    <div>
                      <p className="text-[11px] font-medium uppercase text-muted-foreground">
                        Thời gian
                      </p>
                      <p className="flex items-center gap-1 text-lg font-semibold">
                        <Clock className="h-4 w-4 text-muted-foreground" />
                        {result.inferenceTimeMs} ms
                      </p>
                    </div>
                  </div>
                </div>
              </Card>

              {/* Visual Inspection + Probabilities Grid */}
              {modelId === "cnn-2" ? (
                <div className="space-y-6">
                  {/* Probability Distribution (Full Width) */}
                  <Card>
                    <CardHeader className="pb-3">
                      <CardTitle className="flex items-center gap-2 text-base">
                        <Activity className="h-4 w-4 text-muted-foreground" />
                        Phân bố xác suất các lớp
                      </CardTitle>
                    </CardHeader>
                    <CardContent className="space-y-3.5">
                      {result.probabilities.map((item, idx) => (
                        <div key={item.id} className="space-y-1.5">
                          <div className="flex items-center justify-between text-xs">
                            <span
                              className={cn(
                                "font-medium",
                                idx === 0
                                  ? "text-foreground font-semibold"
                                  : "text-muted-foreground"
                              )}
                            >
                              {item.viLabel}
                            </span>
                            <span className="font-mono font-semibold tabular-nums">
                              {item.probability.toFixed(1)}%
                            </span>
                          </div>
                          <Progress
                            value={item.probability}
                            indicatorClassName={
                              idx === 0 ? "bg-primary" : "bg-muted-foreground/40"
                            }
                          />
                        </div>
                      ))}
                    </CardContent>
                  </Card>

                  {/* 3-Channel OpenCV Visualization (Full Width, Side-by-Side) */}
                  <Card>
                    <CardHeader className="pb-3">
                      <div className="flex items-center justify-between gap-2">
                        <CardTitle className="flex items-center gap-2 text-base">
                          <Eye className="h-4 w-4 text-muted-foreground" />
                          Trực quan hóa 3 kênh đầu vào (OpenCV)
                        </CardTitle>
                        <Badge variant="outline" className="font-mono text-[11px]">
                          224×224×3
                        </Badge>
                      </div>
                    </CardHeader>
                    <CardContent>
                      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                        <div className="space-y-2">
                          <div className="aspect-square overflow-hidden rounded-xl border border-border bg-zinc-950 p-1">
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img
                              src={result.visualizations?.grayscale ?? imagePreviewUrl}
                              alt="Kênh 0 — Ảnh xám chuẩn hóa"
                              className="h-full w-full rounded-lg object-contain"
                            />
                          </div>
                          <div>
                            <p className="text-xs font-semibold text-foreground">
                              Kênh 0 — Ảnh xám chuẩn hóa
                            </p>
                            <p className="text-[11px] text-muted-foreground">
                              Phân vị [1%, 99.5%] trên vùng não
                            </p>
                          </div>
                        </div>

                        <div className="space-y-2">
                          <div className="aspect-square overflow-hidden rounded-xl border border-border bg-zinc-950 p-1">
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img
                              src={result.visualizations?.clahe ?? imagePreviewUrl}
                              alt="Kênh 1 — CLAHE"
                              className="h-full w-full rounded-lg object-contain"
                            />
                          </div>
                          <div>
                            <p className="text-xs font-semibold text-foreground">
                              Kênh 1 — CLAHE
                            </p>
                            <p className="text-[11px] text-muted-foreground">
                              Lưới 8×8, clip=2.0 (rõ lõi u)
                            </p>
                          </div>
                        </div>

                        <div className="space-y-2">
                          <div className="aspect-square overflow-hidden rounded-xl border border-border bg-zinc-950 p-1">
                            {result.visualizations?.sobel ? (
                              /* eslint-disable-next-line @next/next/no-img-element */
                              <img
                                src={result.visualizations.sobel}
                                alt="Kênh 2 — Sobel Edge"
                                className="h-full w-full rounded-lg object-contain"
                              />
                            ) : (
                              <FeatureVisualizer
                                imageSrc={imagePreviewUrl}
                                feature="hog"
                                viewMode="feature"
                              />
                            )}
                          </div>
                          <div>
                            <p className="text-xs font-semibold text-foreground">
                              Kênh 2 — Sobel Edge
                            </p>
                            <p className="text-[11px] text-muted-foreground">
                              Gaussian 3×3 + biên (Inferno)
                            </p>
                          </div>
                        </div>
                      </div>
                    </CardContent>
                  </Card>
                </div>
              ) : (
                <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
                  {/* Visual Inspection */}
                  <Card className="lg:col-span-6">
                    <CardHeader className="pb-3">
                      <CardTitle className="flex items-center gap-2 text-base">
                        <Eye className="h-4 w-4 text-muted-foreground" />
                        Trực quan hóa ảnh & đặc trưng
                      </CardTitle>
                    </CardHeader>
                    <CardContent>
                      <Tabs value={modelId === "svm" && inspectTab === "heatmap" ? "feature" : inspectTab} onValueChange={setInspectTab}>
                        <TabsList className={cn("grid w-full gap-1", modelId === "svm" ? "grid-cols-2" : "grid-cols-3")}>
                          <TabsTrigger value="feature">
                            {result.featureLabel}
                          </TabsTrigger>
                          {modelId !== "svm" && (
                            <TabsTrigger value="heatmap">Vùng chú ý</TabsTrigger>
                          )}
                          <TabsTrigger value="original">Ảnh gốc</TabsTrigger>
                        </TabsList>

                        <TabsContent value="feature">
                          <div className="aspect-square overflow-hidden rounded-xl border border-border bg-zinc-950 p-1">
                            <FeatureVisualizer
                              imageSrc={imagePreviewUrl}
                              feature={result.feature}
                              viewMode="feature"
                            />
                          </div>
                          <p className="mt-2 text-xs text-muted-foreground">
                            Bản đồ đặc trưng{" "}
                            <strong>{FEATURE_OPTIONS[result.feature].label}</strong>{" "}
                            được trích xuất từ ảnh đầu vào.
                          </p>
                        </TabsContent>

                        <TabsContent value="heatmap">
                          <div className="aspect-square overflow-hidden rounded-xl border border-border bg-zinc-950 p-1">
                            <FeatureVisualizer
                              imageSrc={imagePreviewUrl}
                              feature={result.feature}
                              viewMode="heatmap"
                              heatmapFocus={result.heatmapFocus}
                            />
                          </div>
                          <p className="mt-2 text-xs text-muted-foreground">
                            Mô phỏng vùng tập trung (Grad-CAM / ROI) mà mô hình{" "}
                            {model.shortName} chú ý khi phân loại.
                          </p>
                        </TabsContent>

                        <TabsContent value="original">
                          <div className="aspect-square overflow-hidden rounded-xl border border-border bg-zinc-950 p-1">
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img
                              src={imagePreviewUrl}
                              alt="Original Brain MRI"
                              className="h-full w-full rounded-lg object-contain"
                            />
                          </div>
                          <p className="mt-2 text-xs text-muted-foreground">
                            Ảnh MRI đầu vào gốc: {imageName}
                          </p>
                        </TabsContent>
                      </Tabs>
                    </CardContent>
                  </Card>

                  {/* Probability Distribution */}
                  <div className="space-y-6 lg:col-span-6">
                    <Card>
                      <CardHeader className="pb-3">
                        <CardTitle className="flex items-center gap-2 text-base">
                          <Activity className="h-4 w-4 text-muted-foreground" />
                          Phân bố xác suất các lớp
                        </CardTitle>
                      </CardHeader>
                      <CardContent className="space-y-3.5">
                        {result.probabilities.map((item, idx) => (
                          <div key={item.id} className="space-y-1.5">
                            <div className="flex items-center justify-between text-xs">
                              <span
                                className={cn(
                                  "font-medium",
                                  idx === 0
                                    ? "text-foreground font-semibold"
                                    : "text-muted-foreground"
                                )}
                              >
                                {item.viLabel}
                              </span>
                              <span className="font-mono font-semibold">
                                {item.probability.toFixed(1)}%
                              </span>
                            </div>
                            <Progress
                              value={item.probability}
                              indicatorClassName={
                                idx === 0 ? "bg-primary" : "bg-muted-foreground/40"
                              }
                            />
                          </div>
                        ))}
                      </CardContent>
                    </Card>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
