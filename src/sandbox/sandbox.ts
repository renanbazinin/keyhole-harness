import type { ExtraToolDefinition, ToolResult } from "../harness/types.js";

export type SandboxResult = {
  ok: boolean;
  result?: unknown;
  logs: string[];
  error?: string;
  timedOut?: boolean;
  durationMs: number;
};

export type SandboxOptions = {
  timeoutMs?: number;
  signal?: AbortSignal;
};

const DEFAULT_TIMEOUT_MS = 2_000;
const MAX_TIMEOUT_MS = 10_000;

/**
 * Worker script executed inside an isolated Blob Web Worker.
 * Shadows network, storage, and DOM-adjacent globals before running user code.
 */
const SANDBOX_WORKER_SOURCE = `
"use strict";
const post = self.postMessage.bind(self);
const blocked = (name) => () => {
  throw new Error("Blocked in JS sandbox: " + name + " is disabled.");
};

for (const key of ["fetch", "XMLHttpRequest", "WebSocket", "EventSource", "importScripts", "open"]) {
  try {
    Object.defineProperty(self, key, { value: blocked(key), configurable: true, writable: false });
  } catch (_) {}
}
for (const key of ["indexedDB", "caches", "navigator", "localStorage", "sessionStorage"]) {
  try {
    Object.defineProperty(self, key, { value: undefined, configurable: true, writable: false });
  } catch (_) {}
}

function safeFormat(value) {
  if (typeof value === "string") return value;
  if (value === undefined) return "undefined";
  if (value === null || typeof value === "number" || typeof value === "boolean") return String(value);
  if (typeof value === "bigint") return value.toString() + "n";
  if (value instanceof Error) return value.name + ": " + value.message;
  try {
    return JSON.stringify(value);
  } catch (_) {
    return String(value);
  }
}

function toJsonSafe(value, depth = 0, seen = new WeakSet()) {
  if (value === null || value === undefined) return value;
  const t = typeof value;
  if (t === "string" || t === "boolean") return value;
  if (t === "number") return Number.isFinite(value) ? value : String(value);
  if (t === "bigint") return value.toString();
  if (t === "function" || t === "symbol") return String(value);
  if (depth > 8) return "[MaxDepth]";
  if (value instanceof Date) return value.toISOString();
  if (value instanceof Error) return { name: value.name, message: value.message };
  if (typeof value === "object") {
    if (seen.has(value)) return "[Circular]";
    seen.add(value);
    if (Array.isArray(value)) {
      return value.slice(0, 500).map((item) => toJsonSafe(item, depth + 1, seen));
    }
    const out = {};
    const keys = Object.keys(value).slice(0, 200);
    for (const k of keys) {
      out[k] = toJsonSafe(value[k], depth + 1, seen);
    }
    return out;
  }
  return String(value);
}

const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;

function compileCode(code) {
  const trimmed = String(code ?? "").trim();
  if (!trimmed) {
    return () => undefined;
  }
  const args = [
    "console",
    "fetch",
    "XMLHttpRequest",
    "WebSocket",
    "EventSource",
    "importScripts",
    "indexedDB",
    "caches",
    "navigator",
    "localStorage",
    "sessionStorage",
    "self",
    "globalThis",
    "postMessage"
  ];
  const looksLikeStatement =
    /[;\\n]|\\b(?:return|const|let|var|for|while|if|switch|try|function|class|throw)\\b/.test(trimmed);

  if (!looksLikeStatement) {
    try {
      return new AsyncFunction(...args, '"use strict"; return (' + trimmed + ');');
    } catch (_) {
      // Fall through to statement compilation
    }
  }
  return new AsyncFunction(...args, '"use strict";\\n' + trimmed);
}

self.onmessage = async (event) => {
  const { code } = event.data || {};
  const logs = [];
  const pushLog = (prefix, args) => {
    if (logs.length >= 200) return;
    const line = args.map(safeFormat).join(" ");
    logs.push((prefix ? prefix + " " : "") + line.slice(0, 2000));
  };
  const sandboxConsole = {
    log: (...args) => pushLog("", args),
    info: (...args) => pushLog("[info]", args),
    warn: (...args) => pushLog("[warn]", args),
    error: (...args) => pushLog("[error]", args),
  };

  try {
    const fn = compileCode(code);
    const blockedFn = blocked("network");
    const raw = await fn(
      sandboxConsole,
      blockedFn,
      blockedFn,
      blockedFn,
      blockedFn,
      blockedFn,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined
    );
    post({ ok: true, result: toJsonSafe(raw), logs });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    post({ ok: false, error: message, logs });
  }
};
`;

/**
 * Runs JavaScript code inside an isolated Blob Web Worker with a hard timeout,
 * captured console output, and zero DOM or network access.
 * In Node/test environments without the Web Worker API, returns a clean fallback error result.
 */
export async function runJsInSandbox(
  code: string,
  timeoutMsOrOptions: number | SandboxOptions = DEFAULT_TIMEOUT_MS,
): Promise<SandboxResult> {
  const options: SandboxOptions =
    typeof timeoutMsOrOptions === "number" ? { timeoutMs: timeoutMsOrOptions } : timeoutMsOrOptions;
  const timeoutMs = Math.max(50, Math.min(options.timeoutMs ?? DEFAULT_TIMEOUT_MS, MAX_TIMEOUT_MS));
  const startedAt = Date.now();

  if (options.signal?.aborted) {
    return {
      ok: false,
      logs: [],
      error: "Sandbox execution aborted.",
      durationMs: 0,
    };
  }

  if (typeof Worker === "undefined" || typeof Blob === "undefined" || typeof URL?.createObjectURL !== "function") {
    return {
      ok: false,
      logs: [],
      error: "Web Worker JS sandbox is unavailable in this environment (requires browser Worker + Blob APIs).",
      durationMs: Date.now() - startedAt,
    };
  }

  const blob = new Blob([SANDBOX_WORKER_SOURCE], { type: "text/javascript" });
  const blobUrl = URL.createObjectURL(blob);
  const worker = new Worker(blobUrl);

  return new Promise<SandboxResult>((resolve) => {
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const cleanup = () => {
      if (timer !== undefined) clearTimeout(timer);
      options.signal?.removeEventListener("abort", onAbort);
      try {
        worker.terminate();
      } catch {
        // Ignore termination cleanup errors
      }
      try {
        URL.revokeObjectURL(blobUrl);
      } catch {
        // Ignore URL cleanup errors
      }
    };

    const finish = (res: Omit<SandboxResult, "durationMs">) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve({
        ...res,
        durationMs: Date.now() - startedAt,
      });
    };

    const onAbort = () => {
      finish({ ok: false, logs: [], error: "Sandbox execution aborted." });
    };

    options.signal?.addEventListener("abort", onAbort, { once: true });

    timer = setTimeout(() => {
      finish({
        ok: false,
        logs: [],
        error: `Sandbox execution timed out after ${timeoutMs}ms.`,
        timedOut: true,
      });
    }, timeoutMs);

    worker.onmessage = (event: MessageEvent<{ ok: boolean; result?: unknown; logs?: string[]; error?: string }>) => {
      const data = event.data ?? { ok: false, error: "Empty sandbox worker response." };
      finish({
        ok: Boolean(data.ok),
        ...(data.result !== undefined ? { result: data.result } : {}),
        logs: Array.isArray(data.logs) ? data.logs : [],
        ...(data.error ? { error: data.error } : {}),
      });
    };

    worker.onerror = (err: ErrorEvent) => {
      finish({
        ok: false,
        logs: [],
        error: err.message || "Sandbox worker failed.",
      });
    };

    worker.postMessage({ code });
  });
}

/**
 * Creates the optional `run_js_sandbox` harness tool backed by `runJsInSandbox`.
 */
export function createJsSandboxTool(options: { timeoutMs?: number } = {}): ExtraToolDefinition {
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  return {
    declaration: {
      name: "run_js_sandbox",
      description:
        "Execute JavaScript calculations in an isolated Web Worker sandbox (no DOM or network, 2s hard timeout). Use for math, percentages, timestamps, or custom verification. Return a value or log with console.log().",
      parameters: {
        type: "object",
        properties: {
          code: {
            type: "string",
            description: "JavaScript snippet to run. Use `return ...` or an expression, plus optional `console.log(...)`.",
          },
        },
        required: ["code"],
      },
    },
    describe(args) {
      const snippet = String(args.code ?? "").replace(/\s+/g, " ").trim();
      const preview = snippet.length > 56 ? `${snippet.slice(0, 56)}...` : snippet;
      return `run_js_sandbox("${preview}")`;
    },
    async execute(args, context): Promise<ToolResult> {
      const code = typeof args.code === "string" ? args.code : "";
      if (!code.trim()) {
        return { ok: false, logs: [], error: "Provide non-empty JavaScript in `code`." };
      }
      const res = await runJsInSandbox(code, { timeoutMs, signal: context.signal });
      return {
        ok: res.ok,
        ...(res.result !== undefined ? { result: res.result } : {}),
        logs: res.logs,
        ...(res.error ? { error: res.error } : {}),
        ...(res.timedOut ? { timedOut: true } : {}),
        durationMs: res.durationMs,
      };
    },
  };
}
