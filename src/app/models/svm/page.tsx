import { Suspense } from "react";
import { ModelWorkspace } from "@/components/demo/model-workspace";

export default function SvmModelPage() {
  return (
    <Suspense fallback={null}>
      <ModelWorkspace modelId="svm" />
    </Suspense>
  );
}
