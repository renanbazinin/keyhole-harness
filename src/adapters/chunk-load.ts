// Copied from the Studio's src/lib/appUpdate.ts: the two checks the WebGPU adapter needs to tell
// "this app was redeployed" from "the device is offline" when its code cannot be loaded.

/**
 * What browsers and Vite say when the app's own code cannot be loaded: Chrome and Edge, Firefox,
 * Safari, then Vite's preload helper for a chunk's stylesheet. A plain "Failed to fetch" (any
 * request) or Firefox's "NetworkError when attempting to fetch resource." does not match: those are
 * model downloads and server calls, which a retry or a working connection can fix. The words are
 * the same whether a deploy removed the file or the device is offline.
 */
const CHUNK_LOAD_PATTERN =
  /Failed to fetch dynamically imported module|error loading dynamically imported module|Importing a module script failed|Unable to preload CSS/i;

/** How many `cause` links to follow (wrappers seen here are one or two deep). */
const MAX_CAUSE_DEPTH = 5;

/**
 * True when `error` (or an error in its `cause` chain) says a chunk of this app could not be
 * loaded, for any reason: a newer deploy removed it, or the device is offline. Reads the message of
 * errors, of plain objects such as a harness error event `{ message, kind }`, and strings. Never
 * throws.
 */
export function isChunkLoadError(error: unknown): boolean {
  try {
    let current: unknown = error;
    for (let depth = 0; depth <= MAX_CAUSE_DEPTH && current !== null && current !== undefined; depth++) {
      if (typeof current === "string") return CHUNK_LOAD_PATTERN.test(current);
      if (typeof current !== "object") return false;
      const { message, cause } = current as { message?: unknown; cause?: unknown };
      if (typeof message === "string" && CHUNK_LOAD_PATTERN.test(message)) return true;
      current = cause;
    }
  } catch {
    // A getter that throws (a revoked proxy, a hostile object): not something we can read.
  }
  return false;
}

/**
 * True when the browser says the device has no network (`navigator.onLine` is false). Only false
 * is certain: true means a network is connected, not that the app's server answers. Without a
 * navigator (Node) the device counts as online.
 */
export function isOffline(): boolean {
  return typeof navigator !== "undefined" && navigator.onLine === false;
}
