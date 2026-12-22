import { Suspense } from "react";
import { ModelWorkspace } from "@/components/demo/model-workspace";

export default function Cnn1ModelPage() {
  return (
    <Suspense fallback={null}>
      <ModelWorkspace modelId="cnn-1" />
    </Suspense>
  );
}
