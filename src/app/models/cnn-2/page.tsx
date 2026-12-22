import { Suspense } from "react";
import { ModelWorkspace } from "@/components/demo/model-workspace";

export default function Cnn2ModelPage() {
  return (
    <Suspense fallback={null}>
      <ModelWorkspace modelId="cnn-2" />
    </Suspense>
  );
}
