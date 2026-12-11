// DEV-ONLY page that runs SPIKES A, B and C and prints a Markdown report.
import "../index.css";
import type { SpikeMsg, SpikeResults } from "./spike.worker";

interface Run {
  label: string;
  startedAt: Date;
  results: SpikeResults;
  newWorkerToPyodideMs: number;
  mainMemory: string;
}

const runs: Run[] = [];
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const logEl = $("log");
const outEl = $("out");
const fmt = (ms: number | undefined) => (ms === undefined ? "n/a" : `${(ms / 1000).toFixed(2)} s`);

function mainMemory(): string {
  const pm = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
  return pm ? `${(pm.usedJSHeapSize / 2 ** 20).toFixed(0)} MiB` : "not available";
}

function toMarkdown(): string {
  if (runs.length === 0) return "";
  const r0 = runs[0].results;
  const nav = navigator as Navigator & { deviceMemory?: number };
  const md: string[] = [];
  md.push(`## Spike results (${new Date().toISOString().slice(0, 10)})`, "");
  md.push(`- Browser: ${navigator.userAgent}`);
  md.push(`- Logical CPU cores: ${navigator.hardwareConcurrency}; navigator.deviceMemory: ${nav.deviceMemory ?? "n/a"} GB`);
  md.push(`- Pyodide ${r0.pyodideVersion}, Python ${r0.pythonVersion}`, "");

  md.push("### SPIKE A: ONNX export inside Pyodide", "");
  md.push(`Result: **${r0.onnx.result}**`, "");
  for (const s of r0.onnx.steps) md.push(`- ${s}`);
  md.push("");

  md.push("### SPIKE B: packages", "");
  md.push("| Package | In Pyodide list | Version | Import OK | Note |", "|---|---|---|---|---|");
  for (const p of r0.packages) {
    md.push(`| ${p.name} | ${p.inLockfile ? "yes" : "no"} | ${p.importedVersion ?? p.lockVersion ?? "-"} | ${p.importOk ? "yes" : "no"} | ${p.note.replaceAll("|", "/")} |`);
  }
  md.push("");

  md.push("### SPIKE C: performance (50,000 rows, 14 columns, seed 42)", "");
  const keys = [
    ["newWorker", "new Worker() → Pyodide loaded"],
    ["pyodide_load", "Pyodide runtime download + init"],
    ["core_package_load", "loadPackage numpy, pandas, scikit-learn"],
    ["core_import", "import numpy, pandas, sklearn"],
    ["csv_generate_js", "Generate CSV in JS"],
    ["pd_read_csv", "pd.read_csv"],
    ["fit_logreg", "Fit LogisticRegression"],
    ["fit_random_forest_100", "Fit RandomForest (100 trees, n_jobs=1)"],
  ] as const;
  md.push(`| Step | ${runs.map((r) => r.label).join(" | ")} |`, `|---|${runs.map(() => "---|").join("")}`);
  for (const [k, name] of keys) {
    md.push(`| ${name} | ${runs.map((r) => fmt(k === "newWorker" ? r.newWorkerToPyodideMs : r.results.timings[k])).join(" | ")} |`);
  }
  md.push("");
  md.push("Memory (after the RandomForest fit):", "");
  for (const r of runs) {
    md.push(`- ${r.label}: main-thread JS heap ${r.mainMemory}; ${Object.entries(r.results.memory).map(([k, v]) => `${k}: ${v}`).join("; ")}`);
  }
  md.push("- Worker process memory from Chrome/Edge Task Manager (Shift+Esc): _fill in by hand_");
  md.push("");
  md.push("Sanity checks:", "");
  for (const [k, v] of Object.entries(r0.perfCheck)) md.push(`- ${k}: ${v}`);
  return md.join("\n");
}

function runSpikes(label: string): void {
  const buttons = document.querySelectorAll("button");
  buttons.forEach((b) => (b.disabled = true));
  logEl.textContent = "";
  const startedAt = new Date();
  const mainT0 = performance.timeOrigin + performance.now();
  const worker = new Worker(new URL("./spike.worker.ts", import.meta.url), { type: "module" });
  const finish = () => {
    worker.terminate();
    buttons.forEach((b) => (b.disabled = false));
  };
  worker.onmessage = (e: MessageEvent<SpikeMsg>) => {
    const m = e.data;
    if (m.kind === "log") logEl.textContent += `${m.text}\n`;
    else if (m.kind === "timing") logEl.textContent += `  ${m.name}: ${fmt(m.ms)}\n`;
    else if (m.kind === "fatal") {
      logEl.textContent += `FATAL: ${m.message}\n`;
      finish();
    } else if (m.kind === "done") {
      const r = m.results;
      runs.push({
        label,
        startedAt,
        results: r,
        newWorkerToPyodideMs: r.workerStartedAt + r.timings.worker_start_to_pyodide_loaded - mainT0,
        mainMemory: mainMemory(),
      });
      outEl.textContent = toMarkdown();
      (window as unknown as { __spikeMarkdown?: string }).__spikeMarkdown = outEl.textContent;
      logEl.textContent += "Done.\n";
      finish();
    }
  };
  worker.onerror = (e) => {
    logEl.textContent += `Worker error: ${e.message}\n`;
    finish();
  };
  worker.postMessage({ kind: "run" });
}

$("run-cold").addEventListener("click", () => runSpikes("cold"));
$("run-warm").addEventListener("click", () => runSpikes("warm"));
$("copy").addEventListener("click", () => void navigator.clipboard.writeText(outEl.textContent ?? ""));
