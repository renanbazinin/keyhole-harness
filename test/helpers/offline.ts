/**
 * A browser's `navigator.onLine` for tests: false is a device without a network, which browsers
 * report while offline. Node's navigator has no `onLine` (so code under test counts it as online),
 * and its other properties (language, languages, userAgent, platform, hardwareConcurrency, locks)
 * are getters on its prototype that read private fields: a spread copies none of them, and an
 * object built on it throws when one is read. The stub is therefore a proxy that answers `onLine`
 * and hands everything else to Node's navigator (to an empty object on a Node without one).
 *
 * Undo it with `vi.unstubAllGlobals()` in `afterEach`, so no other test sees it.
 */
import { vi } from "vitest";

export function stubOnLine(onLine: boolean): void {
  const node: object = (globalThis as { navigator?: object }).navigator ?? {};
  vi.stubGlobal(
    "navigator",
    new Proxy(node, { get: (target, key) => (key === "onLine" ? onLine : Reflect.get(target, key)) }),
  );
}
