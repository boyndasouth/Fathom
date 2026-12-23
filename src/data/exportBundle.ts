// M7a: pure helpers for the export panel: the ZIP (fflate), its manifest, the status line, and the
// ONNX file and its input description pulled out of a bundle.
import { zipSync } from "fflate";
import type { ExportFile, ExportOnnx, ExportPayload } from "../worker/protocol";
import { isOnnxInputsDoc, type OnnxInputsDoc } from "./onnxFeeds";

/** Fixed timestamp for every ZIP entry, so the same bundle gives the same ZIP bytes. */
const ZIP_MTIME = new Date(Date.UTC(2020, 0, 1));

/** Folder name inside the ZIP (and the ZIP's file name without ".zip"). */
export function bundleFolder(modelId: string): string {
  const safe = modelId.replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "") || "model";
  return `fathom-${safe}`;
}

export interface ManifestEntry {
  path: string;
  bytes: number;
}

/** What the ZIP will contain: every file under one folder, in bundle order. */
export function zipManifest(files: readonly ExportFile[], folder: string): ManifestEntry[] {
  return files.map((f) => ({ path: `${folder}/${f.name}`, bytes: f.bytes.byteLength }));
}

export function zipBundle(files: readonly ExportFile[], folder: string): Uint8Array {
  const tree: Record<string, [Uint8Array, { mtime: Date; level: 0 | 6 }]> = {};
  for (const f of files) {
    // ONNX and pickle files barely compress; store them as they are.
    const level = /\.(onnx|pkl)$/.test(f.name) ? 0 : 6;
    tree[`${folder}/${f.name}`] = [f.bytes, { mtime: ZIP_MTIME, level }];
  }
  return zipSync(tree);
}

/** The status line under the download button, in plain words. */
export function onnxStatusLine(onnx: ExportOnnx): string {
  if (onnx.ok && "maxAbsDiff" in onnx) {
    // M10b, regression: predictions within a tolerance (no tie rule).
    return `Includes ONNX (checked against Python on ${onnx.parityRows} rows: every prediction within ${onnx.maxAbsDiff === 0 ? "0 (identical)" : onnx.maxAbsDiff.toPrecision(2)}, limit ${onnx.tolerance.toPrecision(2)}).`;
  }
  if (onnx.ok) {
    const ties = onnx.tiedRowsSkipped;
    const note = ties ? `; ${ties} tied ${ties === 1 ? "row" : "rows"} skipped in the label check` : "";
    return `Includes ONNX (checked against Python on ${onnx.parityRows} rows${note}).`;
  }
  const reason = onnx.reason.trim().replace(/([^.!?])$/, "$1.");
  // The 32-bit reason already speaks of the Python scorer: finish that sentence instead of repeating it.
  if (reason.endsWith("The Python scorer is exact.")) return `No ONNX for this model: ${reason.slice(0, -1)} and is included.`;
  return `No ONNX for this model: ${reason} The Python scorer is included.`;
}

export function bundleFile(payload: Pick<ExportPayload, "files">, name: string): ExportFile | undefined {
  return payload.files.find((f) => f.name === name);
}

/** The ONNX file and its input description, when the bundle has them (and they look right). */
export function onnxFromBundle(payload: ExportPayload): { bytes: Uint8Array; doc: OnnxInputsDoc } | null {
  if (!payload.onnx.ok) return null;
  const model = bundleFile(payload, "model.onnx");
  const inputs = bundleFile(payload, "onnx_inputs.json");
  if (!model || !inputs) return null;
  try {
    const doc: unknown = JSON.parse(new TextDecoder().decode(inputs.bytes));
    return isOnnxInputsDoc(doc) ? { bytes: model.bytes, doc } : null;
  } catch {
    return null;
  }
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}
