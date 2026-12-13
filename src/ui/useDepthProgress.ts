// M9a: how far the user has got, read from the store (see depth.ts).
import { useStore } from "../state/store";
import type { DepthProgress } from "./depth";

export function useDepthProgress(): DepthProgress {
  const data = useStore((s) => s.file !== null);
  const target = useStore((s) => s.targetColumn !== null);
  const checks = useStore((s) => s.preflight.kind === "done");
  const models = useStore((s) => s.search.kind === "done");
  return { data, target, checks, models };
}
