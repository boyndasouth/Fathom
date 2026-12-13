/// <reference lib="webworker" />
// Fathom's service worker (M7b), built by vite-plugin-pwa ("injectManifest").
//
// - Precache: the hashed app shell (HTML, JS, CSS, icons, samples). Workbox replaces
//   self.__WB_MANIFEST with the list at build time and removes entries an older build had.
// - Runtime CacheFirst: onnxruntime's .wasm, /pyodide/<version>/* and /duckdb/<version>/* (files never change for a
//   version), each in a cache named with its version. Only GETs to our own site with a 200 answer are
//   cached; a CSV the user loads never goes through fetch, and nothing POSTed is cached.
// - On activate: delete caches of older Pyodide or DuckDB versions.
// - "prompt" updates: a new version waits until the page asks it to take over (the update banner).
import { clientsClaim } from "workbox-core";
import { cleanupOutdatedCaches, createHandlerBoundToURL, precacheAndRoute } from "workbox-precaching";
import { NavigationRoute, registerRoute } from "workbox-routing";
import { CacheFirst } from "workbox-strategies";
import { ORT_VERSION, ORT_WASM_PATH } from "./data/ortVersion";
import { duckdbCacheName, ortCacheName, pyodideCacheName, staleCaches } from "./offline/cacheNames";
import { PYODIDE_BASE, PYODIDE_VERSION } from "./worker/pyodideVersion";

declare const self: ServiceWorkerGlobalScope & { __WB_MANIFEST: (string | { url: string; revision: string | null })[] };

const DUCKDB_BASE = `/duckdb/${__DUCKDB_VERSION__}/`;
const CURRENT = [pyodideCacheName(PYODIDE_VERSION), duckdbCacheName(__DUCKDB_VERSION__), ortCacheName(ORT_VERSION)];

precacheAndRoute(self.__WB_MANIFEST);
cleanupOutdatedCaches();
// Any page address (a reload of "/" or "/?parity=1") gets the cached app page.
registerRoute(new NavigationRoute(createHandlerBoundToURL("index.html"), { denylist: [/^\/spike\.html/, /^\/pyodide\//, /^\/duckdb\//] }));

/** Cache only complete answers: a 200 that isn't a partial (Range) response. */
const onlyComplete = {
  cacheWillUpdate: async ({ response }: { response: Response }) => (response.status === 200 ? response : null),
};

for (const [base, cacheName] of [
  [PYODIDE_BASE, CURRENT[0]],
  [DUCKDB_BASE, CURRENT[1]],
] as const) {
  registerRoute(
    ({ url, request }) => request.method === "GET" && url.origin === self.location.origin && url.pathname.startsWith(base),
    // ignoreVary: a versioned file is the same bytes whatever the request headers. (Some servers, like
    // `vite preview`, send "Vary: Origin"; a module import has an Origin header and a plain fetch
    // doesn't, so without this a cached file would be missed offline.)
    new CacheFirst({ cacheName, plugins: [onlyComplete], matchOptions: { ignoreVary: true } }),
  );
}

// onnxruntime's .wasm (14.2 MiB): not precached (M8a), so a first visit isn't slowed while Python downloads.
registerRoute(
  ({ url, request }) => request.method === "GET" && url.origin === self.location.origin && ORT_WASM_PATH.test(url.pathname),
  new CacheFirst({ cacheName: CURRENT[2], plugins: [onlyComplete], matchOptions: { ignoreVary: true } }),
);

self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      for (const name of staleCaches(await caches.keys(), CURRENT)) await caches.delete(name);
    })(),
  );
});

self.addEventListener("message", (event) => {
  if ((event.data as { type?: string } | null)?.type === "SKIP_WAITING") void self.skipWaiting();
});

// The first install has nothing to wait for: take control of open pages right away, so the first visit
// already gets its runtime files cached. (An update still waits for the banner's "Reload".)
clientsClaim();
