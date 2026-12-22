"use client";

import * as React from "react";
import Link from "next/link";
import {
  ArrowRight,
  Brain,
  Cpu,
  Layers,
  Sparkles,
  FolderUp,
} from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from "recharts";
import {
  MODELS_LIST,
  FEATURE_OPTIONS,
  type ModelId,
} from "@/lib/models-config";
import { useDemoHistory } from "@/lib/history-store";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { ConfusionMatrix } from "@/components/demo/confusion-matrix";

export default function DashboardOverviewPage() {
  const { batchResults } = useDemoHistory();
  const [selectedEvalModel, setSelectedEvalModel] =
    React.useState<ModelId>("svm");

  React.useEffect(() => {
    const firstWithResult = MODELS_LIST.find((m) => batchResults[m.id]);
    if (firstWithResult && !batchResults[selectedEvalModel]) {
      setSelectedEvalModel(firstWithResult.id);
    }
  }, [batchResults, selectedEvalModel]);

  const activeBatch = batchResults[selectedEvalModel];

  const chartData = MODELS_LIST.map((m) => {
    const res = batchResults[m.id];
    return {
      name: m.shortName,
      Accuracy: res ? res.accuracy : m.benchmark.accuracy,
      Precision: res ? res.precision : m.benchmark.precision,
      Recall: res ? res.recall : m.benchmark.recall,
      "F1-Score": res ? res.f1Score : m.benchmark.f1Score,
    };
  });

  return (
    <div className="space-y-8">
      {/* HERO: Clean, Crisp, Biggest & Most Prominent */}
      <div className="rounded-2xl border border-border bg-card p-7 sm:p-9 shadow-xs">
        <div className="flex flex-col gap-5">
          <div className="flex items-center gap-5">
            <div className="flex h-16 w-16 shrink-0 items-center justify-center rounded-2xl bg-primary text-primary-foreground shadow-sm">
              <Brain className="h-9 w-9" />
            </div>
            <div className="space-y-1">
              <h1 className="text-4xl font-black tracking-tight text-foreground sm:text-5xl">
                NeuroScan CV
              </h1>
              <p className="text-lg font-bold tracking-tight text-foreground/85 sm:text-xl">
                CS231 • Brain MRI Demo
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <Link href="/models/svm">
              <Button size="sm" className="h-9 px-5 text-xs font-semibold">
                Bắt đầu
                <ArrowRight className="h-3.5 w-3.5" />
              </Button>
            </Link>
          </div>
        </div>
      </div>

      {/* 3 Model Cards (No muted descriptions, no bottom buttons) */}
      <div className="space-y-3.5">
        <h2 className="text-xl font-bold tracking-tight">
          Mô hình &amp; Feature
        </h2>

        <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
          {MODELS_LIST.map((model) => {
            const Icon =
              model.id === "svm"
                ? Cpu
                : model.id === "cnn-1"
                ? Layers
                : Sparkles;
            const evalRes = batchResults[model.id];

            return (
              <Card
                key={model.id}
                className="flex flex-col justify-between transition-all hover:border-primary/60 hover:shadow-md"
              >
                <CardHeader className="pb-3">
                  <Link href={model.route} className="group flex items-center justify-between">
                    <div className="flex items-center gap-3">
                      <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-primary/10 text-primary transition-transform group-hover:scale-105">
                        <Icon className="h-5.5 w-5.5" />
                      </div>
                      <CardTitle className="text-xl font-bold tracking-tight group-hover:underline">
                        {model.name}
                      </CardTitle>
                    </div>
                    <ArrowRight className="h-4.5 w-4.5 text-muted-foreground transition-transform group-hover:translate-x-1 group-hover:text-foreground" />
                  </Link>
                </CardHeader>

                <CardContent className="space-y-4">
                  <div className="flex flex-wrap gap-2">
                    {model.supportedFeatures.map((feat) => (
                      <Link
                        key={feat}
                        href={`${model.route}?feature=${feat}`}
                        className="rounded-lg border border-primary/25 bg-primary/10 px-3 py-1 text-xs font-bold text-primary transition-colors hover:bg-primary hover:text-primary-foreground"
                      >
                        {FEATURE_OPTIONS[feat].shortLabel}
                      </Link>
                    ))}
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <div className="rounded-xl border border-border bg-muted/30 p-3">
                      <span className="text-xs font-medium text-muted-foreground">
                        Accuracy
                      </span>
                      <p className="mt-0.5 text-2xl font-semibold tabular-nums text-foreground">
                        {evalRes ? evalRes.accuracy : model.benchmark.accuracy}%
                      </p>
                    </div>
                    <div className="rounded-xl border border-border bg-muted/30 p-3">
                      <span className="text-xs font-medium text-muted-foreground">
                        F1-Score
                      </span>
                      <p className="mt-0.5 text-2xl font-semibold tabular-nums text-foreground">
                        {evalRes ? evalRes.f1Score : model.benchmark.f1Score}%
                      </p>
                    </div>
                  </div>
                </CardContent>
              </Card>
            );
          })}
        </div>
      </div>

      {/* Test Set Evaluation on Dashboard: Confusion Matrix + Highlighted Scores */}
      <Card>
        <CardHeader className="pb-4">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <CardTitle className="text-xl font-bold">
              Kết quả tập Test &amp; Ma trận nhầm lẫn
            </CardTitle>

            <div className="inline-flex rounded-lg border border-border bg-muted/60 p-1 self-start">
              {MODELS_LIST.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setSelectedEvalModel(m.id)}
                  className={cn(
                    "rounded-md px-3 py-1.5 text-xs font-semibold transition-all cursor-pointer",
                    selectedEvalModel === m.id
                      ? "bg-background text-foreground shadow-xs"
                      : "text-muted-foreground hover:text-foreground"
                  )}
                >
                  {m.shortName}
                </button>
              ))}
            </div>
          </div>
        </CardHeader>

        <CardContent>
          {activeBatch ? (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-start">
              <div className="space-y-4 lg:col-span-5">
                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-xl border border-border bg-muted/30 p-4">
                    <span className="text-xs font-medium text-muted-foreground">
                      Accuracy
                    </span>
                    <p className="mt-1 text-3xl font-semibold tabular-nums text-foreground">
                      {activeBatch.accuracy}%
                    </p>
                    <p className="mt-0.5 text-xs text-muted-foreground">
                      {activeBatch.correctCount}/{activeBatch.totalImages} ảnh đúng
                    </p>
                  </div>
                  <div className="rounded-xl border border-border bg-muted/30 p-4">
                    <span className="text-xs font-medium text-muted-foreground">
                      Precision
                    </span>
                    <p className="mt-1 text-3xl font-semibold tabular-nums text-foreground">
                      {activeBatch.precision}%
                    </p>
                  </div>
                  <div className="rounded-xl border border-border bg-muted/30 p-4">
                    <span className="text-xs font-medium text-muted-foreground">
                      Recall
                    </span>
                    <p className="mt-1 text-3xl font-semibold tabular-nums text-foreground">
                      {activeBatch.recall}%
                    </p>
                  </div>
                  <div className="rounded-xl border border-border bg-muted/30 p-4">
                    <span className="text-xs font-medium text-muted-foreground">
                      F1-Score
                    </span>
                    <p className="mt-1 text-3xl font-semibold tabular-nums text-foreground">
                      {activeBatch.f1Score}%
                    </p>
                  </div>
                </div>

                <div className="flex items-center justify-between rounded-lg border border-border px-4 py-2.5 text-xs font-medium">
                  <span>
                    Feature: <strong>{activeBatch.featureLabel}</strong>
                  </span>
                  <span className="text-muted-foreground">{activeBatch.timestamp}</span>
                </div>
              </div>

              <div className="lg:col-span-7">
                <ConfusionMatrix matrix={activeBatch.confusionMatrix} />
              </div>
            </div>
          ) : (
            <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-border py-10 px-4 text-center">
              <FolderUp className="mb-2.5 h-8 w-8 text-muted-foreground" />
              <p className="text-sm font-semibold">
                Chưa có kết quả Test tập ảnh cho {MODELS_LIST.find((m) => m.id === selectedEvalModel)?.name}
              </p>
              <Link href={`/models/${selectedEvalModel}`} className="mt-4">
                <Button size="sm">
                  Test tập ảnh ngay
                  <ArrowRight className="h-3.5 w-3.5" />
                </Button>
              </Link>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Full-width 4-Metric Benchmark Chart */}
      <Card>
        <CardHeader>
          <CardTitle className="text-lg font-bold">
            Biểu đồ Accuracy, Precision, Recall &amp; F1-Score
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="h-[320px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chartData}
                margin={{ top: 8, right: 16, left: -12, bottom: 0 }}
              >
                <CartesianGrid
                  strokeDasharray="3 3"
                  className="stroke-border"
                  vertical={false}
                />
                <XAxis
                  dataKey="name"
                  tick={{ fontSize: 13 }}
                  className="fill-muted-foreground"
                />
                <YAxis
                  domain={[60, 100]}
                  tick={{ fontSize: 13 }}
                  className="fill-muted-foreground"
                  unit="%"
                />
                <Tooltip
                  contentStyle={{
                    borderRadius: "8px",
                    fontSize: "13px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "13px" }} />
                <Bar
                  dataKey="Accuracy"
                  fill="#10b981"
                  radius={[5, 5, 0, 0]}
                  maxBarSize={36}
                />
                <Bar
                  dataKey="Precision"
                  fill="#3b82f6"
                  radius={[5, 5, 0, 0]}
                  maxBarSize={36}
                />
                <Bar
                  dataKey="Recall"
                  fill="#f59e0b"
                  radius={[5, 5, 0, 0]}
                  maxBarSize={36}
                />
                <Bar
                  dataKey="F1-Score"
                  fill="#8b5cf6"
                  radius={[5, 5, 0, 0]}
                  maxBarSize={36}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
