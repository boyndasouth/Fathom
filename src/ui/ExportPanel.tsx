// M7a: "Export and test a row". Download any trained model as a ZIP (always a Python scorer; ONNX when
// it passes the parity check), and predict a hand-entered row, labelled with the engine that made the
// prediction. The row also appears as a star in the 3D cloud.
// M10b: regression models export the same way (ONNX only when every prediction is within the tolerance), and
// test-a-row shows the predicted number, where it falls among the training rows, and the engine.
import { useCallback, useEffect, useRef, useState } from "react";
import { afterExport } from "../offline/offline";
import { query, FULL_TABLE, SAMPLE_TABLE } from "../data/duckdb";
import { devParity } from "../data/devFlags";
import { bundleFolder, formatBytes, onnxFromBundle, onnxStatusLine, zipBundle, zipManifest } from "../data/exportBundle";
import { loadOnnx, ORT_VERSION, type OnnxModel } from "../data/onnxRun";
import { isRegOutputs } from "../data/onnxFeeds";
import { percentileText } from "../data/errors";
import { fmtAmount, isSvmModel, PLATT_NOTE } from "../data/leaderboard";
import EngineNote from "./EngineNote";
import {
  applyStats,
  buildMediansSql,
  buildTopValuesSql,
  formFields,
  rangeHint,
  rowFromForm,
  unusedColumns,
  valuesFromRow,
  type FormField,
  type FormValues,
} from "../data/testRow";
import { pythonBusy, useStore } from "../state/store";
import { newJobId, runJob } from "../worker/client";
import { isAnyPredictRowPayload, isExportPayload, taskOf, type AnyModelResult, type ExportPayload } from "../worker/protocol";

type JobState = { kind: "idle" } | { kind: "running"; stage: string; pct: number } | { kind: "error"; message: string };

function download(bytes: Uint8Array, name: string): void {
  const url = URL.createObjectURL(new Blob([bytes as BlobPart], { type: "application/zip" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

const pct = (p: number) => `${(100 * p).toFixed(1)}%`;

// ---------------------------------------------------------------- test a row

interface Prediction {
  modelId: string;
  modelLabel: string;
  predicted: string;
  proba: Record<string, number> | null;
  /** M10b, regression: the predicted number and the share of training rows below it (0–100). */
  value?: number;
  percentile?: number;
  engine: "onnx" | "python";
  engineNote: string;
  ms: number;
  parity?: { python: string; same: boolean; maxDiff: number | null };
}

type FormState = { kind: "loading" } | { kind: "ready"; fields: FormField[]; typical: FormValues } | { kind: "error"; message: string };

function useFormFields(): FormState {
  const pf = useStore((s) => s.preflight);
  const profile = useStore((s) => s.profile);
  const target = useStore((s) => s.targetColumn);
  const sampled = useStore((s) => s.sampled);
  const [state, setState] = useState<FormState>({ kind: "loading" });
  useEffect(() => {
    if (pf.kind !== "done" || !profile || !target) return;
    let alive = true;
    const base = formFields(pf.payload.columns, profile, target);
    const table = sampled ? SAMPLE_TABLE : FULL_TABLE;
    const topSql = buildTopValuesSql(table, base);
    const medSql = buildMediansSql(table, base);
    Promise.all([topSql ? query(topSql) : Promise.resolve([]), medSql ? query(medSql) : Promise.resolve([{}])]).then(
      ([top, med]) => {
        if (!alive) return;
        const { fields, typical } = applyStats(base, top, med[0] ?? null);
        setState({ kind: "ready", fields, typical });
      },
      (err: unknown) => alive && setState({ kind: "error", message: err instanceof Error ? err.message : String(err) }),
    );
    return () => {
      alive = false;
    };
  }, [pf, profile, target, sampled]);
  return state;
}

function TestRow({ model, bundle }: { model: AnyModelResult; bundle: ExportPayload | null }) {
  const form = useFormFields();
  const pf = useStore((s) => s.preflight);
  const target = useStore((s) => s.targetColumn) ?? "";
  const selectedRow = useStore((s) => s.selectedRow);
  const busy = useStore(pythonBusy);
  const [edited, setValues] = useState<FormValues | null>(null);
  const values = edited ?? (form.kind === "ready" ? form.typical : null);
  const [result, setResult] = useState<Prediction | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const onnxCache = useRef<{ bundle: ExportPayload; model: OnnxModel } | null>(null);
  const [showParity] = useState(devParity);
  useEffect(
    () => () => {
      void onnxCache.current?.model.release();
      useStore.getState().setTestRow(null);
    },
    [],
  );

  const onnx = bundle ? onnxFromBundle(bundle) : null;
  const engineLine = onnx
    ? `Predicted by the exported ONNX file (onnxruntime-web ${ORT_VERSION}, in this browser).`
    : bundle
      ? "Predicted in Python (no ONNX file)."
      : "Predicted in Python (no ONNX file yet: press Download model to make one).";

  const predict = useCallback(async () => {
    if (form.kind !== "ready" || !values) return;
    const { row, errors } = rowFromForm(form.fields, values);
    if (errors.length) {
      setError(errors.join(" "));
      return;
    }
    setError(null);
    setRunning(true);
    const t0 = performance.now();
    try {
      // Python always answers too: its PCA position places the star (and ?parity=1 compares).
      const pyPromise = runJob({ type: "predictRow", id: newJobId("testrow"), modelId: model.modelId, row });
      let predicted: string;
      let proba: Record<string, number> | null;
      let value: number | undefined;
      let engine: Prediction["engine"];
      if (onnx && bundle) {
        if (onnxCache.current?.bundle !== bundle) {
          void onnxCache.current?.model.release();
          onnxCache.current = { bundle, model: await loadOnnx(onnx.bytes, onnx.doc.inputs, onnx.doc.outputs) };
        }
        const ans = await onnxCache.current.model.run([row]);
        const outputs = onnx.doc.outputs;
        if (isRegOutputs(outputs)) {
          if (ans.values.length !== 1) throw new Error("The ONNX file returned the wrong number of predictions.");
          value = ans.values[0];
          predicted = fmtAmount(value);
          proba = null;
        } else {
          predicted = ans.labels[0];
          const k = outputs.classes.length;
          proba = Object.fromEntries(outputs.classes.map((c, j) => [c, ans.proba[j]]));
          if (ans.proba.length !== k) throw new Error("The ONNX file returned the wrong number of probabilities.");
        }
        engine = "onnx";
      } else {
        predicted = "";
        proba = null;
        engine = "python";
      }
      const py = await pyPromise;
      if (!isAnyPredictRowPayload(py) || taskOf(py) !== taskOf(model)) throw new Error("Python sent back an unexpected answer.");
      let parity: Prediction["parity"];
      let percentile: number | undefined;
      if (py.task === "regression") {
        percentile = py.percentile;
        if (engine === "python") {
          value = py.predicted;
          predicted = fmtAmount(value);
        } else {
          // Same tolerance as the export's parity check (1e-4 × the target's spread).
          const tol = bundle && bundle.onnx.ok && "tolerance" in bundle.onnx ? bundle.onnx.tolerance : 0;
          const maxDiff = Math.abs((value ?? NaN) - py.predicted);
          parity = { python: fmtAmount(py.predicted), same: maxDiff <= tol, maxDiff: Number.isFinite(maxDiff) ? maxDiff : null };
        }
      } else {
        if (engine === "python") {
          predicted = py.predicted;
          proba = py.proba ?? null;
        }
        if (engine === "onnx") {
          const pyProba = py.proba ?? {};
          const diffs = Object.entries(proba ?? {}).map(([c, p]) => Math.abs(p - (pyProba[c] ?? NaN)));
          const maxDiff = diffs.length ? Math.max(...diffs) : null;
          parity = { python: py.predicted, same: py.predicted === predicted && maxDiff !== null && maxDiff <= 1e-4, maxDiff };
        }
      }
      setResult({
        modelId: model.modelId,
        modelLabel: model.label,
        predicted,
        proba,
        value,
        percentile,
        engine,
        engineNote: engineLine,
        ms: performance.now() - t0,
        parity,
      });
      useStore.getState().setTestRow({ rowPca: py.rowPca, predicted, value, modelLabel: model.label, engine });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  }, [form, values, model, onnx, bundle, engineLine]);

  if (form.kind === "loading" || !values) return <p className="busy">Preparing the form…</p>;
  if (form.kind === "error") return <p className="error">Couldn't build the form: {form.message}</p>;
  const unused = pf.kind === "done" ? unusedColumns(pf.payload.columns, target) : [];
  const set = (col: string, v: string) => setValues({ ...values, [col]: v });

  return (
    <div className="test-row">
      <h3>Test a row</h3>
      <p className="hint">
        Type in a row the model has never seen and see what it predicts. Empty boxes count as missing values (the model
        fills them in the same way it did during training).
      </p>
      <div className="search-row">
        <button type="button" disabled={!selectedRow} onClick={() => selectedRow && form.kind === "ready" && setValues(valuesFromRow(form.fields, selectedRow, form.typical))}>
          Fill from the selected cloud row
        </button>
        <button type="button" onClick={() => setValues(form.typical)}>
          Fill with typical values
        </button>
        {!selectedRow && <span className="hint">Click a dot in “Explore your data” to copy its values here.</span>}
      </div>
      <div className="test-form">
        {form.fields.map((f) => {
          const id = `testrow-${f.column}`;
          const v = values[f.column] ?? "";
          return (
            <label key={f.column} htmlFor={id}>
              <span className="test-col">{f.column}</span>
              {f.kind === "number" && (
                <input id={id} type="number" step="any" value={v} placeholder="missing" onChange={(e) => set(f.column, e.target.value)} />
              )}
              {f.kind === "date" && <input id={id} type="date" value={v} onChange={(e) => set(f.column, e.target.value)} />}
              {(f.kind === "category" || f.kind === "boolean") && (
                <select id={id} value={v} onChange={(e) => set(f.column, e.target.value)}>
                  <option value="">(missing)</option>
                  {(f.kind === "boolean" ? ["true", "false"] : f.options ?? []).map((o) => (
                    <option key={o} value={o}>
                      {o}
                    </option>
                  ))}
                </select>
              )}
              <span className="hint">{f.kind === "number" ? rangeHint(f) : f.kind === "category" ? `${f.options?.length ?? 0} values seen` : ""}</span>
            </label>
          );
        })}
      </div>
      {unused.length > 0 && <p className="hint">Not used by the models, so not asked: {unused.join(", ")}.</p>}
      <div className="search-row">
        <button type="button" disabled={running || busy} onClick={() => void predict()}>
          Predict this row
        </button>
        <span className="hint">{busy ? "Wait for training or tuning to finish (Python is busy)." : engineLine}</span>
      </div>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {result && (
        <div className="test-result" role="status">
          {result.value !== undefined ? (
            <>
              <p>
                Predicted {target}: <strong className="test-pred">{result.predicted}</strong>{" "}
                <span className="hint">({result.modelLabel})</span>
              </p>
              {result.percentile !== undefined && <p className="hint">{percentileText(result.percentile)}.</p>}
            </>
          ) : (
            <p>
              <strong>{result.modelLabel}</strong> predicts <strong className="test-pred">{result.predicted}</strong> for this row.
            </p>
          )}
          <p className={result.engine === "onnx" ? "engine engine-onnx" : "engine"}>{result.engineNote}</p>
          {result.proba && (
            <table className="columns test-proba">
              <thead>
                <tr>
                  <th scope="col">Class</th>
                  <th scope="col">How sure (probability)</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(result.proba).map(([c, p]) => (
                  <tr key={c} className={c === result.predicted ? "is-target" : undefined}>
                    <td>{c}</td>
                    <td>
                      <span className="proba-bar" style={{ width: `${Math.round(p * 120)}px` }} /> {pct(p)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {result.proba && isSvmModel(result.modelId) && <p className="hint platt-note">{PLATT_NOTE}</p>}
          <EngineNote modelId={result.modelId} />
          <p className="hint">
            Your row is the ★ star in the 3D view (“Explore your data”, PCA view), in the colour of its predicted{" "}
            {result.value !== undefined ? "value on the colour scale" : "class"}. Its place there is a squeezed 3D picture of all its columns, like
            every other dot.
          </p>
          {showParity && result.parity && (
            <p className={result.parity.same ? "notice-ok" : "error"}>
              Dev parity check: ONNX says {result.predicted}, Python says {result.parity.python}; {result.value !== undefined ? "difference" : "largest probability difference"}{" "}
              {result.parity.maxDiff === null ? "n/a" : result.parity.maxDiff.toExponential(1)}. {result.parity.same ? "Match." : "MISMATCH."}
            </p>
          )}
          {showParity && !result.parity && <p className="hint">Dev parity check: no ONNX file for this model, so nothing to compare.</p>}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- export

function Exporter({ models }: { models: AnyModelResult[] }) {
  const busy = useStore(pythonBusy);
  const worker = useStore((s) => s.workerStatus);
  const [modelId, setModelId] = useState(models[0].modelId);
  // Each bundle remembers the leaderboard entry it was made from: a new tune replaces "<family>_tuned".
  const [bundles, setBundles] = useState<Record<string, { payload: ExportPayload; made: AnyModelResult }>>({});
  const [job, setJob] = useState<JobState>({ kind: "idle" });
  const [showFiles, setShowFiles] = useState(false);
  const alive = useRef(true);
  // Set in the effect body too: React StrictMode (dev) unmounts and mounts once more.
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);
  const model = models.find((m) => m.modelId === modelId) ?? models[0];
  const held = bundles[model.modelId];
  const bundle = held && held.made === model ? held.payload : null;
  const folder = bundleFolder(model.modelId);

  const exportAndDownload = useCallback(async () => {
    let b = bundle;
    if (!b) {
      setJob({ kind: "running", stage: "Starting", pct: 0 });
      try {
        const payload = await runJob({ type: "exportOnnx", id: newJobId("export"), modelId: model.modelId }, (stage, p) => {
          if (alive.current) setJob({ kind: "running", stage, pct: p });
        });
        if (!isExportPayload(payload) || payload.modelId !== model.modelId) throw new Error("Python sent back an unexpected bundle.");
        b = payload;
        if (!alive.current) return;
        setBundles((prev) => ({ ...prev, [payload.modelId]: { payload, made: model } }));
        // The exporter's wheels were just downloaded: keep them for exporting offline later.
        void afterExport();
        setJob({ kind: "idle" });
      } catch (err) {
        if (alive.current) setJob({ kind: "error", message: err instanceof Error ? err.message : String(err) });
        return;
      }
    }
    download(zipBundle(b.files, folder), `${folder}.zip`);
  }, [bundle, model, folder]);

  const blocked = worker.kind !== "ready" ? "Python isn't ready." : busy ? "Wait for training or tuning to finish (Python is busy)." : null;
  return (
    <>
      <div className="search-row">
        <label>
          Model{" "}
          <select value={model.modelId} onChange={(e) => setModelId(e.target.value)} disabled={job.kind === "running"}>
            {models.map((m, i) => (
              <option key={m.modelId} value={m.modelId}>
                {i === 0 ? `${m.label} (top-ranked)` : m.label}
              </option>
            ))}
          </select>
        </label>
        <button type="button" className="primary" disabled={blocked !== null || job.kind === "running"} onClick={() => void exportAndDownload()}>
          Download model (.zip)
        </button>
        {blocked && <span className="hint">{blocked}</span>}
      </div>
      <EngineNote modelId={model.modelId} />
      {job.kind === "running" && (
        <div className="preflight-progress" role="status" aria-live="polite">
          <progress max={100} value={job.pct} /> {job.stage}…
        </div>
      )}
      {job.kind === "error" && (
        <p className="error" role="alert">
          The export failed: {job.message}
        </p>
      )}
      {bundle && (
        <div className="export-result">
          <p className={bundle.onnx.ok ? "notice-ok" : "notice notice-warn"}>{onnxStatusLine(bundle.onnx)}</p>
          <p className="hint">
            {folder}.zip: a Python scorer (<code>python score.py input.csv &gt; predictions.csv</code>), the model as a pickle,
            a model card (README.md) and the exact library versions{bundle.onnx.ok ? ", plus model.onnx for ONNX tools" : ""}.{" "}
            <code>python score.py --check your-training.csv</code> checks the folder works on your computer. Made in{" "}
            {(bundle.ms / 1000).toFixed(1)} s, all in this browser.
            <button type="button" className="link" aria-expanded={showFiles} onClick={() => setShowFiles((s) => !s)}>
              {showFiles ? "Hide files" : "Show files"}
            </button>
          </p>
          {showFiles && (
            <ul className="export-files">
              {zipManifest(bundle.files, folder).map((f) => (
                <li key={f.path}>
                  <code>{f.path}</code> <span className="hint">{formatBytes(f.bytes)}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
      <TestRow model={model} bundle={bundle} />
    </>
  );
}

export default function ExportPanel() {
  const search = useStore((s) => s.search);
  if (search.kind !== "done") return null;
  const models = (search.payload.results as AnyModelResult[]).filter((r) => r.status === "done");
  if (models.length === 0) return null;
  return (
    <section className="export-panel">
      <h2>Export and test a row</h2>
      <p className="hint">
        Take a trained model with you. The download always works with plain Python. An ONNX file (a format many other
        tools can run) is added only when it gives the same answers as Python on held-out rows.
      </p>
      {/* A new training run means new models in Python: start over. */}
      <Exporter key={search.runId} models={models} />
    </section>
  );
}
