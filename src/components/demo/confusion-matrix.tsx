"use client";

import { BRAIN_CLASSES } from "@/lib/models-config";
import { cn } from "@/lib/utils";

interface ConfusionMatrixProps {
  matrix: number[][];
  className?: string;
}

const SHORT_LABELS = ["Glioma", "Meningioma", "Pituitary"];

export function ConfusionMatrix({ matrix, className }: ConfusionMatrixProps) {
  const maxVal = Math.max(1, ...matrix.flatMap((row) => row));
  const total = matrix.flat().reduce((acc, v) => acc + v, 0) || 1;

  return (
    <div className={cn("overflow-x-auto", className)}>
      <table className="w-full min-w-[380px] border-collapse text-center text-sm">
        <thead>
          <tr>
            <th
              rowSpan={2}
              colSpan={2}
              className="border border-border bg-muted/40 px-3 py-2 text-xs font-semibold text-muted-foreground"
            >
              Ma trận nhầm lẫn
            </th>
            <th
              colSpan={3}
              className="border border-border bg-muted/40 px-3 py-2 text-xs font-bold uppercase tracking-wider text-foreground"
            >
              Dự đoán (Predicted)
            </th>
          </tr>
          <tr>
            {SHORT_LABELS.map((lbl) => (
              <th
                key={lbl}
                className="w-1/4 border border-border bg-muted/25 px-2 py-2 text-xs font-semibold text-foreground"
              >
                {lbl}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {BRAIN_CLASSES.map((rowClass, rIdx) => (
            <tr key={rowClass.id}>
              {rIdx === 0 && (
                <th
                  rowSpan={3}
                  className="w-10 border border-border bg-muted/40 px-2 py-2 text-xs font-bold uppercase tracking-wider text-foreground [writing-mode:vertical-rl] rotate-180"
                >
                  Thực tế (Actual)
                </th>
              )}
              <th className="border border-border bg-muted/25 px-3 py-2 text-right text-xs font-semibold text-foreground whitespace-nowrap">
                {SHORT_LABELS[rIdx]}
              </th>
              {BRAIN_CLASSES.map((colClass, cIdx) => {
                const val = matrix[rIdx]?.[cIdx] ?? 0;
                const isDiag = rIdx === cIdx;
                const intensity = val / maxVal;
                const pct = ((val / total) * 100).toFixed(0);

                return (
                  <td
                    key={colClass.id}
                    title={`Thực tế: ${SHORT_LABELS[rIdx]} | Dự đoán: ${SHORT_LABELS[cIdx]} → ${val} ảnh (${pct}%)`}
                    className={cn(
                      "h-14 border border-border px-2 py-1.5 transition-colors",
                      val === 0 && "bg-background text-muted-foreground/50"
                    )}
                    style={
                      val > 0
                        ? {
                            backgroundColor: isDiag
                              ? `rgba(16, 185, 129, ${0.14 + intensity * 0.36})`
                              : `rgba(239, 68, 68, ${0.1 + intensity * 0.28})`,
                          }
                        : undefined
                    }
                  >
                    <div className="text-base font-semibold tabular-nums leading-tight text-foreground">
                      {val}
                    </div>
                    {val > 0 && (
                      <div className="text-[11px] font-medium text-muted-foreground">
                        {pct}%
                      </div>
                    )}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
