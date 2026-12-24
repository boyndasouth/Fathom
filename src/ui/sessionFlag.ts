// M13b: a yes/no choice remembered until the tab is closed. Storage can be blocked: then it just isn't remembered.
type Store = Pick<Storage, "getItem" | "setItem">;

const session = (): Store | null => {
  try {
    return typeof sessionStorage === "undefined" ? null : sessionStorage;
  } catch {
    return null;
  }
};

export const ALL_METRICS = "fathom.allMetrics";

export function readFlag(key: string, store: Store | null = session()): boolean {
  try {
    return store?.getItem(key) === "1";
  } catch {
    return false;
  }
}

export function writeFlag(key: string, on: boolean, store: Store | null = session()): void {
  try {
    store?.setItem(key, on ? "1" : "0");
  } catch {
    // Not remembered; the toggle still works.
  }
}
