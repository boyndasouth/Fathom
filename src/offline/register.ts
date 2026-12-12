// Service worker registration (M7b) and the install prompt. Called once from main.tsx.
//
// "prompt" updates: when a new deploy's service worker is installed and waiting, the page shows
// "Update ready – reload"; pressing it tells the waiting worker to take over and reloads.
import { registerSW } from "virtual:pwa-register";
import { create } from "zustand";
import { refreshOffline, useOffline } from "./offline";

/** Chrome/Edge's install prompt event (not in TypeScript's DOM types). */
interface BeforeInstallPromptEvent extends Event {
  prompt(): Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

export interface InstallState {
  /** The saved prompt; null when the browser doesn't offer one or the app is already installed. */
  prompt: BeforeInstallPromptEvent | null;
  installed: boolean;
}

export const useInstall = create<InstallState>(() => ({ prompt: null, installed: false }));

function isStandalone(): boolean {
  return window.matchMedia?.("(display-mode: standalone)").matches || (navigator as { standalone?: boolean }).standalone === true;
}

/** Show the browser's install dialog. Returns true when the user installed the app. */
export async function installApp(): Promise<boolean> {
  const p = useInstall.getState().prompt;
  if (!p) return false;
  useInstall.setState({ prompt: null }); // a prompt can be used once
  await p.prompt();
  const { outcome } = await p.userChoice;
  return outcome === "accepted";
}

let started = false;

export function startPwa(): void {
  if (started || typeof window === "undefined") return;
  started = true;

  useInstall.setState({ installed: isStandalone() });
  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault(); // keep it for our own "Install app" button
    if (!isStandalone()) useInstall.setState({ prompt: e as BeforeInstallPromptEvent });
  });
  window.addEventListener("appinstalled", () => useInstall.setState({ prompt: null, installed: true }));

  if (!("serviceWorker" in navigator)) return;
  const updateSW = registerSW({
    immediate: true,
    onNeedRefresh() {
      useOffline.setState({ updateReady: true, applyUpdate: () => void updateSW(true) });
    },
    onRegisteredSW(_url, reg) {
      // The first install activates by itself; refresh the status once it has.
      const sw = reg?.installing ?? reg?.waiting;
      sw?.addEventListener("statechange", () => void refreshOffline());
      void refreshOffline();
    },
    onRegisterError(err) {
      console.warn("[fathom offline] service worker registration failed", err);
    },
  });
}
