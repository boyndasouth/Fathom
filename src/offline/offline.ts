// Offline use, page side (M7b): make sure the runtime files are in the service worker's caches, report
// the offline status, ask for persistent storage and show how much is stored.
//
// The service worker caches /pyodide/ and /duckdb/ files as they are fetched, but on the very first
// visit the Python worker may start before the service worker controls the page, so its downloads
// bypass the cache. After Python loads, `fillCaches("app")` adds whatever is missing (the files are
// normally still in the browser's HTTP cache, so this rarely downloads again).
import { create } from "zustand";
import { DUCKDB_BASE, DUCKDB_FILES_JSON, DUCKDB_VERSION, pickedDuckDbBundle } from "../data/duckdb";
import { PYODIDE_BASE, PYODIDE_FILES_JSON, PYODIDE_VERSION } from "../worker/pyodideVersion";
import {
  duckdbCacheName,
  neededFiles,
  offlineStatus,
  pyodideCacheName,
  type DuckDbFiles,
  type NeededFiles,
  type OfflineStatus,
  type PyodideFiles,
} from "./cacheNames";

export interface OfflineState {
  /** False in dev, in browsers without service workers, or before the first install finished. */
  swActive: boolean;
  status: OfflineStatus;
  /** Browser-reported storage for this site (all caches and databases), when available. */
  usedBytes: number | null;
  quotaBytes: number | null;
  persisted: boolean | null;
  needed: NeededFiles | null;
  /** "Prepare for offline" in progress, or its last error. */
  preparing: boolean;
  error: string | null;
  /** A new version is installed and waiting; calling `applyUpdate` reloads into it. */
  updateReady: boolean;
  applyUpdate: (() => void) | null;
}

export const useOffline = create<OfflineState>(() => ({
  swActive: false,
  status: "not_cached",
  usedBytes: null,
  quotaBytes: null,
  persisted: null,
  needed: null,
  preparing: false,
  error: null,
  updateReady: false,
  applyUpdate: null,
}));

const supported = (): boolean => typeof window !== "undefined" && "serviceWorker" in navigator && "caches" in window;

function cacheFor(path: string): string {
  return path.startsWith(DUCKDB_BASE) ? duckdbCacheName(DUCKDB_VERSION) : pyodideCacheName(PYODIDE_VERSION);
}

async function loadNeeded(): Promise<NeededFiles> {
  const have = useOffline.getState().needed;
  if (have) return have;
  const [py, duck] = await Promise.all(
    [PYODIDE_FILES_JSON, DUCKDB_FILES_JSON].map(async (u) => {
      const res = await fetch(u);
      if (!res.ok) throw new Error(`Couldn't read ${u} (HTTP ${res.status}).`);
      return res.json() as Promise<unknown>;
    }),
  );
  const needed = neededFiles(
    py as PyodideFiles,
    PYODIDE_BASE,
    PYODIDE_FILES_JSON,
    duck as DuckDbFiles,
    DUCKDB_BASE,
    DUCKDB_FILES_JSON,
    pickedDuckDbBundle() ?? "eh",
  );
  useOffline.setState({ needed });
  return needed;
}

async function cachedSet(paths: readonly string[]): Promise<Set<string>> {
  const out = new Set<string>();
  const opened = new Map<string, Cache>();
  for (const p of paths) {
    const name = cacheFor(p);
    if (!opened.has(name)) opened.set(name, await caches.open(name));
    if (await opened.get(name)!.match(p, { ignoreVary: true })) out.add(p);
  }
  return out;
}

/** Re-read what is cached and how much storage is used. Safe to call any time. */
export async function refreshOffline(): Promise<void> {
  if (!supported()) return;
  try {
    const reg = await navigator.serviceWorker.getRegistration();
    const swActive = Boolean(reg?.active);
    const needed = await loadNeeded();
    const cached = await cachedSet([...needed.app, ...needed.exporter]);
    const est = navigator.storage?.estimate ? await navigator.storage.estimate() : null;
    const persisted = navigator.storage?.persisted ? await navigator.storage.persisted() : null;
    useOffline.setState({
      swActive,
      status: offlineStatus(needed, (p) => cached.has(p), swActive),
      usedBytes: est?.usage ?? null,
      quotaBytes: est?.quota ?? null,
      persisted,
    });
  } catch (err) {
    useOffline.setState({ error: err instanceof Error ? err.message : String(err) });
  }
}

/** Put any missing files of a group into the cache ("app" after Python loads; "exporter" after an
 *  export, or from the "Prepare for offline" button, which needs internet for whatever is missing). */
export async function fillCaches(group: "app" | "exporter" | "all"): Promise<void> {
  if (!supported()) return;
  const needed = await loadNeeded();
  const paths = group === "app" ? needed.app : group === "exporter" ? needed.exporter : [...needed.app, ...needed.exporter];
  const have = await cachedSet(paths);
  for (const p of paths) {
    if (have.has(p)) continue;
    const cache = await caches.open(cacheFor(p));
    await cache.add(p); // rejects on a non-200 answer: nothing half-stored
  }
}

let persistAsked = false;

/** After the first successful Python load: cache what is missing, ask to keep the storage, refresh. */
export async function afterPythonReady(): Promise<void> {
  if (!supported()) return;
  try {
    await fillCaches("app");
    if (!persistAsked && navigator.storage?.persist) {
      persistAsked = true;
      await navigator.storage.persist();
    }
  } catch (err) {
    console.warn("[fathom offline] couldn't cache the runtime files", err);
  }
  await refreshOffline();
}

/** After an export (the exporter wheels were just downloaded): keep them for offline exports. */
export async function afterExport(): Promise<void> {
  if (!supported()) return;
  try {
    await fillCaches("exporter");
  } catch (err) {
    console.warn("[fathom offline] couldn't cache the exporter files", err);
  }
  await refreshOffline();
}

/** The "Prepare for offline" button: fetch everything missing, exporter included. */
export async function prepareForOffline(): Promise<void> {
  useOffline.setState({ preparing: true, error: null });
  try {
    await fillCaches("all");
  } catch (err) {
    useOffline.setState({ error: `Couldn't download everything (are you online?): ${err instanceof Error ? err.message : String(err)}` });
  } finally {
    useOffline.setState({ preparing: false });
    await refreshOffline();
  }
}
