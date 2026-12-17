// From the Studio's test/adapters-v2.test.ts (tiny-harness-studio at 12757f9): the cases that test only the harness.
import { afterEach, describe, expect, it, vi } from "vitest";
import { prebuiltAppConfig } from "@mlc-ai/web-llm";
import {
  classifyLoadError,
  createWebLlmAdapter,
  DEFAULT_WEBLLM_MODEL,
  FEATURED_WEBLLM_PRESET_IDS,
  FEATURED_WEBLLM_PRESETS,
  fitForVramMB,
  getWebLlmPreset,
  isAbortError,
  presetAvailability,
  probeModelCache,
  readWebLlmSpeed,
  recommendPreset,
  resolveLoadableModelId,
  visiblePresetIdFor,
  VISIBLE_WEBLLM_PRESETS,
  WEBLLM_PRESETS,
  WebLlmLoadError,
  type CacheStorageLike,
  type WebGpuSupport,
  type WebLlmEngineLike,
  type WebLlmInitProgress,
  type WebLlmRuntime,
  type WebLlmUsageReport,
} from "../src/adapters/webllm.js";
import {
  checkWebGpuSupport,
  isWebGpuDeviceLost,
  WEBGPU_ADAPTER_TIMEOUT_MS,
  WEBGPU_ADAPTER_TIMEOUT_REASON,
} from "../src/adapters/webllm.js";
import {
  detectLanguageDirective,
  ModelRequestError,
  withRetry,
  type ModelRequest,
} from "../src/index.js";
import type { LoadErrorCode } from "../src/adapters/webllm.js";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const GPU_F16: WebGpuSupport = { supported: true, hasShaderF16: true };
const GPU_NO_F16: WebGpuSupport = { supported: true, hasShaderF16: false };
const NO_GPU: WebGpuSupport = {
  supported: false,
  reason: "navigator.gpu is unavailable: this browser does not expose WebGPU, or it is turned off.",
};

type CreateWorkerEngine = WebLlmRuntime["createWorkerEngine"];

/** Lets queued promise callbacks and zero-delay timers run. */
async function flush(rounds = 5): Promise<void> {
  for (let i = 0; i < rounds; i++) await new Promise<void>((resolve) => setTimeout(resolve, 0));
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

/** Never settles, like a web-llm worker call once its worker is gone. */
function never<T>(): Promise<T> {
  return new Promise<T>(() => undefined);
}

async function rejectionOf(promise: Promise<unknown>): Promise<unknown> {
  try {
    await promise;
  } catch (err) {
    return err;
  }
  throw new Error("Expected the promise to reject.");
}

function messageOf(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

class FakeWorker {
  terminated = 0;
  private readonly listeners = new Map<string, Set<(event: Event) => void>>();

  addEventListener(type: string, listener: (event: Event) => void): void {
    const set = this.listeners.get(type) ?? new Set<(event: Event) => void>();
    set.add(listener);
    this.listeners.set(type, set);
  }

  removeEventListener(type: string, listener: (event: Event) => void): void {
    this.listeners.get(type)?.delete(listener);
  }

  terminate(): void {
    this.terminated += 1;
  }

  emit(type: string, event: { message?: string }): void {
    for (const listener of [...(this.listeners.get(type) ?? [])]) listener(event as unknown as Event);
  }

  listenerCount(type: string): number {
    return this.listeners.get(type)?.size ?? 0;
  }

  asWorker(): Worker {
    return this as unknown as Worker;
  }
}

type FakeEngine = WebLlmEngineLike & { unloads: number; interrupts: number };

function fakeEngine(
  options: {
    reply?: string;
    create?: (request: Record<string, unknown>) => Promise<unknown>;
    unload?: () => Promise<void>;
  } = {},
): FakeEngine {
  const engine: FakeEngine = {
    unloads: 0,
    interrupts: 0,
    chat: {
      completions: {
        create:
          options.create ??
          (async () => ({
            choices: [{ message: { content: options.reply ?? "ok" }, finish_reason: "stop" }],
            usage: { prompt_tokens: 10, completion_tokens: 2 },
          })),
      },
    },
    unload: async () => {
      engine.unloads += 1;
      await options.unload?.();
    },
    interruptGenerate: () => {
      engine.interrupts += 1;
    },
  };
  return engine;
}

function fakeRuntime(createWorkerEngine: CreateWorkerEngine): WebLlmRuntime {
  return {
    createWorkerEngine,
    createEngine: () => Promise.reject(new Error("A main-thread engine was not expected.")),
    functionCallingModelIds: [],
  };
}

/** A WebLLM adapter wired to fake WebGPU, runtime and workers. */
function lifecycleAdapter(options: {
  createWorkerEngine: CreateWorkerEngine;
  checkWebGpu?: () => Promise<WebGpuSupport>;
  initProgressCallback?: (report: WebLlmInitProgress) => void;
}) {
  const workers: FakeWorker[] = [];
  const createWorker = vi.fn(() => {
    const worker = new FakeWorker();
    workers.push(worker);
    return worker.asWorker();
  });
  const adapter = createWebLlmAdapter({
    modelId: DEFAULT_WEBLLM_MODEL,
    createWorker,
    checkWebGpu: options.checkWebGpu ?? (async () => GPU_F16),
    loadRuntime: async () => fakeRuntime(options.createWorkerEngine),
    ...(options.initProgressCallback ? { initProgressCallback: options.initProgressCallback } : {}),
  });
  return { adapter, workers, createWorker };
}

function userRequest(text: string): ModelRequest {
  return { system: "", messages: [{ role: "user", parts: [{ text }] }] };
}

async function* streamOf(chunks: readonly unknown[]): AsyncGenerator<unknown> {
  for (const chunk of chunks) yield chunk;
}

// ---------------------------------------------------------------------------
// WebLLM load / unload lifecycle
// ---------------------------------------------------------------------------

describe("WebLLM load lifecycle", () => {
  it("loads in a worker, shares concurrent load() calls and forwards progress", async () => {
    const engine = fakeEngine();
    const created = deferred<WebLlmEngineLike>();
    const progress: WebLlmInitProgress[] = [];
    const createWorkerEngine = vi.fn<CreateWorkerEngine>((_worker, _modelId, engineConfig) => {
      engineConfig.initProgressCallback?.({
        progress: 0.5,
        timeElapsed: 1,
        text: "Fetching param cache[1/2]: 700MB fetched. 50% completed",
      });
      return created.promise;
    });
    const { adapter, workers, createWorker } = lifecycleAdapter({
      createWorkerEngine,
      initProgressCallback: (report) => progress.push(report),
    });

    const first = adapter.load();
    const second = adapter.load();
    await flush();
    expect(createWorker).toHaveBeenCalledTimes(1);
    expect(createWorkerEngine).toHaveBeenCalledTimes(1);
    expect(createWorkerEngine.mock.calls[0]?.[1]).toBe(DEFAULT_WEBLLM_MODEL);
    expect(createWorkerEngine.mock.calls[0]?.[3]).toMatchObject({ context_window_size: 4096 });
    expect(progress.map((p) => p.progress)).toEqual([0.5]);
    expect(adapter.isLoaded()).toBe(false);

    created.resolve(engine);
    await Promise.all([first, second]);
    expect(adapter.isLoaded()).toBe(true);
    await adapter.load();
    expect(createWorkerEngine).toHaveBeenCalledTimes(1);
    expect(workers[0]?.terminated).toBe(0);
    expect(workers[0]?.listenerCount("error")).toBe(0);
  });

  it("rejects an already-aborted signal at once without starting anything", async () => {
    const checkWebGpu = vi.fn(async () => GPU_F16);
    const { adapter, createWorker } = lifecycleAdapter({ createWorkerEngine: () => never(), checkWebGpu });
    const controller = new AbortController();
    controller.abort();

    const err = await rejectionOf(adapter.load(controller.signal));
    expect(isAbortError(err)).toBe(true);
    expect(err).toBeInstanceOf(DOMException);
    await flush();
    expect(checkWebGpu).not.toHaveBeenCalled();
    expect(createWorker).not.toHaveBeenCalled();
  });

  it("cancels before the worker exists: AbortError, and no worker is ever spawned", async () => {
    const probe = deferred<WebGpuSupport>();
    const createWorkerEngine = vi.fn<CreateWorkerEngine>(() => never());
    const { adapter, createWorker } = lifecycleAdapter({ createWorkerEngine, checkWebGpu: () => probe.promise });
    const controller = new AbortController();

    const loading = adapter.load(controller.signal);
    await flush();
    controller.abort();
    expect(isAbortError(await rejectionOf(loading))).toBe(true);

    probe.resolve(GPU_F16);
    await flush();
    expect(createWorker).not.toHaveBeenCalled();
    expect(createWorkerEngine).not.toHaveBeenCalled();
    expect(adapter.isLoaded()).toBe(false);
  });

  it("cancels while the engine is being created: terminates the worker, and a later load starts fresh", async () => {
    const engine = fakeEngine();
    let calls = 0;
    const createWorkerEngine = vi.fn<CreateWorkerEngine>(() => (++calls === 1 ? never() : Promise.resolve(engine)));
    const { adapter, workers } = lifecycleAdapter({ createWorkerEngine });
    const controller = new AbortController();

    const loading = adapter.load(controller.signal);
    await flush();
    expect(createWorkerEngine).toHaveBeenCalledTimes(1);
    controller.abort();
    expect(isAbortError(await rejectionOf(loading))).toBe(true);
    expect(workers[0]?.terminated).toBe(1);
    expect(adapter.isLoaded()).toBe(false);

    await adapter.load();
    expect(createWorkerEngine).toHaveBeenCalledTimes(2);
    expect(workers).toHaveLength(2);
    expect(workers[1]?.terminated).toBe(0);
    expect(adapter.isLoaded()).toBe(true);
  });

  it("aborting one caller's signal cancels the shared load for every caller", async () => {
    const { adapter, workers } = lifecycleAdapter({ createWorkerEngine: () => never() });
    const controller = new AbortController();
    const mine = adapter.load(controller.signal);
    const theirs = adapter.load();
    await flush();
    controller.abort();
    expect(isAbortError(await rejectionOf(mine))).toBe(true);
    expect(isAbortError(await rejectionOf(theirs))).toBe(true);
    expect(workers).toHaveLength(1);
    expect(workers[0]?.terminated).toBe(1);
  });

  it("unload() during a load cancels it, and load() afterwards works", async () => {
    const engine = fakeEngine({ reply: "back again" });
    let calls = 0;
    const createWorkerEngine = vi.fn<CreateWorkerEngine>(() => (++calls === 1 ? never() : Promise.resolve(engine)));
    const { adapter, workers } = lifecycleAdapter({ createWorkerEngine });

    const loading = adapter.load();
    await flush();
    await adapter.unload();
    expect(isAbortError(await rejectionOf(loading))).toBe(true);
    expect(workers[0]?.terminated).toBe(1);

    await adapter.load();
    expect(adapter.isLoaded()).toBe(true);
    expect((await adapter.send(userRequest("hi"))).text).toBe("back again");
  });

  it("unload() waits at most 2 s for the engine to free memory, then terminates the worker", async () => {
    const engine = fakeEngine({ unload: () => never() });
    const { adapter, workers } = lifecycleAdapter({ createWorkerEngine: async () => engine });
    await adapter.load();

    vi.useFakeTimers();
    try {
      let settled = false;
      const unloading = adapter.unload().then(() => {
        settled = true;
      });
      await vi.advanceTimersByTimeAsync(1999);
      expect(settled).toBe(false);
      expect(workers[0]?.terminated).toBe(0);
      await vi.advanceTimersByTimeAsync(1);
      await unloading;
      expect(settled).toBe(true);
      expect(workers[0]?.terminated).toBe(1);
      expect(engine.unloads).toBe(1);
      expect(engine.interrupts).toBe(1);
      expect(adapter.isLoaded()).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  it("unload() terminates the worker as soon as the engine is freed, and settles even when nothing is loaded", async () => {
    const engine = fakeEngine();
    const { adapter, workers } = lifecycleAdapter({ createWorkerEngine: async () => engine });
    await adapter.load();
    await adapter.unload();
    expect(engine.unloads).toBe(1);
    expect(workers[0]?.terminated).toBe(1);
    await expect(adapter.unload()).resolves.toBeUndefined();
    expect(workers[0]?.terminated).toBe(1);
  });

  it("load() right after unload() waits for it, so two engines never hold GPU memory at once", async () => {
    const release = deferred<void>();
    const first = fakeEngine({ unload: () => release.promise });
    const second = fakeEngine({ reply: "second" });
    let calls = 0;
    const createWorkerEngine = vi.fn<CreateWorkerEngine>(async () => (++calls === 1 ? first : second));
    const { adapter, workers } = lifecycleAdapter({ createWorkerEngine });
    await adapter.load();

    const unloading = adapter.unload();
    const reloading = adapter.load();
    await flush();
    expect(createWorkerEngine).toHaveBeenCalledTimes(1);

    release.resolve();
    await unloading;
    await reloading;
    expect(createWorkerEngine).toHaveBeenCalledTimes(2);
    expect(workers[0]?.terminated).toBe(1);
    expect((await adapter.send(userRequest("hi"))).text).toBe("second");
  });

  it("send() and generateText() after unload() fail fast instead of loading again", async () => {
    const engine = fakeEngine({ reply: "restored" });
    const createWorkerEngine = vi.fn<CreateWorkerEngine>(async () => engine);
    const { adapter } = lifecycleAdapter({ createWorkerEngine });
    await adapter.load();
    await adapter.unload();

    const sendError = await rejectionOf(adapter.send(userRequest("hello")));
    expect(sendError).toBeInstanceOf(ModelRequestError);
    expect((sendError as ModelRequestError).kind).toBe("invalid");
    expect(messageOf(sendError)).toMatch(/not loaded/i);
    const textError = await rejectionOf(adapter.generateText!({ system: "", prompt: "x", maxOutputTokens: 16 }));
    expect(textError).toBeInstanceOf(ModelRequestError);
    expect(createWorkerEngine).toHaveBeenCalledTimes(1);

    await adapter.load();
    expect((await adapter.send(userRequest("hello"))).text).toBe("restored");
  });

  it("a request still waiting on the engine rejects when unload() is called", async () => {
    const engine = fakeEngine({ create: () => never() });
    const adapter = createWebLlmAdapter({ engine });
    const sending = adapter.send(userRequest("hello"));
    const summarizing = adapter.generateText!({ system: "", prompt: "summarize", maxOutputTokens: 32 });
    await flush();

    await adapter.unload();
    const sendError = await rejectionOf(sending);
    expect(sendError).toBeInstanceOf(ModelRequestError);
    expect(messageOf(sendError)).toMatch(/unloaded/i);
    expect(await rejectionOf(summarizing)).toBeInstanceOf(ModelRequestError);
    expect(engine.interrupts).toBeGreaterThanOrEqual(1);
  });

  it("a stream that stalls mid-reply rejects when unload() is called", async () => {
    let sent = false;
    const engine = fakeEngine({
      create: async () => ({
        [Symbol.asyncIterator]: () => ({
          next: () => {
            if (sent) return never<IteratorResult<unknown>>();
            sent = true;
            return Promise.resolve({ done: false, value: { choices: [{ delta: { content: "Hel" }, finish_reason: null }] } });
          },
        }),
      }),
    });
    const adapter = createWebLlmAdapter({ engine });
    const deltas: string[] = [];
    const sending = adapter.send(userRequest("hello"), { onText: (delta) => deltas.push(delta) });
    await flush();
    expect(deltas.join("")).toBe("Hel");

    await adapter.unload();
    expect(messageOf(await rejectionOf(sending))).toMatch(/unloaded/i);
  });

  it("never hands a starting request the engine that unload() just released", async () => {
    const create = vi.fn(async () => ({ choices: [{ message: { content: "late" }, finish_reason: "stop" }] }));
    const adapter = createWebLlmAdapter({ engine: fakeEngine({ create }) });
    const sending = adapter.send(userRequest("hello"));
    void adapter.unload();
    expect(messageOf(await rejectionOf(sending))).toMatch(/unloaded/i);
    expect(create).not.toHaveBeenCalled();
  });

  it("a worker script error while creating the engine rejects with worker-failed and terminates the worker", async () => {
    const { adapter, workers } = lifecycleAdapter({ createWorkerEngine: () => never() });
    const loading = adapter.load();
    await flush();
    workers[0]?.emit("error", { message: "Uncaught SyntaxError: Unexpected token '<'" });

    const err = await rejectionOf(loading);
    expect(err).toBeInstanceOf(WebLlmLoadError);
    const coded = classifyLoadError(err);
    expect(coded.code).toBe("worker-failed");
    expect(coded.detail).toContain("Unexpected token");
    expect(workers[0]?.terminated).toBe(1);
    expect(workers[0]?.listenerCount("error")).toBe(0);
  });

  it("reports an unsupported GPU from the probe without loading the runtime or spawning a worker", async () => {
    const loadRuntime = vi.fn(async () => fakeRuntime(() => never()));
    const createWorker = vi.fn(() => new FakeWorker().asWorker());
    const adapter = createWebLlmAdapter({ checkWebGpu: async () => NO_GPU, loadRuntime, createWorker });

    const err = await rejectionOf(adapter.load());
    expect(err).toBeInstanceOf(WebLlmLoadError);
    expect(classifyLoadError(err)).toEqual({ code: "webgpu-unsupported", detail: NO_GPU.reason });
    expect(loadRuntime).not.toHaveBeenCalled();
    expect(createWorker).not.toHaveBeenCalled();
  });

  it("wraps engine failures with a code, keeps web-llm's raw text, and lets the next load() retry", async () => {
    const raw =
      "ShaderF16SupportError: This model requires WebGPU extension shader-f16, which is not enabled in this browser.";
    const engine = fakeEngine();
    let calls = 0;
    const createWorkerEngine = vi.fn<CreateWorkerEngine>(() =>
      ++calls === 1 ? Promise.reject(raw) : Promise.resolve(engine),
    );
    const { adapter, workers } = lifecycleAdapter({ createWorkerEngine });

    const err = await rejectionOf(adapter.load());
    expect(err).toBeInstanceOf(WebLlmLoadError);
    expect((err as WebLlmLoadError).code).toBe("shader-f16-unsupported");
    expect(classifyLoadError(err).detail).toContain(raw);
    expect(workers[0]?.terminated).toBe(1);

    await adapter.load();
    expect(adapter.isLoaded()).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// Load error codes
// ---------------------------------------------------------------------------

describe("classifyLoadError", () => {
  const cases: Array<[string, unknown, LoadErrorCode]> = [
    [
      "web-llm's shader-f16 error string",
      "ShaderF16SupportError: This model requires WebGPU extension shader-f16, which is not enabled in this browser.",
      "shader-f16-unsupported",
    ],
    [
      "a lost device (even though it mentions OOM)",
      new Error(
        "DeviceLostError: The WebGPU device was lost while loading the model. This issue often occurs due to running out of memory (OOM).",
      ),
      "device-lost",
    ],
    ["plain out of memory", new Error("Out of memory: failed to allocate a 1.2 GB buffer"), "out-of-memory"],
    [
      "a buffer above the GPU limit",
      new RangeError("Buffer size (2147483648) exceeds the max buffer size limit (maxBufferSize: 1073741824)."),
      "out-of-memory",
    ],
    ["a Cache Storage quota error", new DOMException("The quota has been exceeded.", "QuotaExceededError"), "storage-full"],
    [
      "a failed Cache.put",
      new TypeError("Failed to execute 'put' on 'Cache': Unexpected internal error."),
      "storage-full",
    ],
    ["a failed fetch", new TypeError("Failed to fetch"), "network"],
    ["Firefox's failed fetch", new TypeError("NetworkError when attempting to fetch resource."), "network"],
    ["being offline", new Error("net::ERR_INTERNET_DISCONNECTED"), "network"],
    [
      "Chrome's failed import of an app chunk",
      new TypeError("Failed to fetch dynamically imported module: https://example.test/assets/index-Ab12Cd.js"),
      "app-updated",
    ],
    [
      "Firefox's failed import of an app chunk",
      new TypeError("error loading dynamically imported module: https://example.test/assets/index-Ab12Cd.js"),
      "app-updated",
    ],
    ["Safari's failed import of an app chunk", new TypeError("Importing a module script failed."), "app-updated"],
    [
      "a chunk's stylesheet that Vite could not preload",
      new Error("Unable to preload CSS for /tiny-harness-studio/assets/katexRender-Ef56.css"),
      "app-updated",
    ],
    [
      "a failed import whose file name reads like another error",
      new TypeError("Failed to fetch dynamically imported module: https://example.test/assets/allocation-quota-Ab12.js"),
      "app-updated",
    ],
    [
      "a failed import as the cause",
      new Error("Could not start the engine", {
        cause: new TypeError("Failed to fetch dynamically imported module: https://example.test/assets/index-Ab12Cd.js"),
      }),
      "app-updated",
    ],
    [
      "missing WebGPU",
      new Error(
        "WebGPUNotAvailableError: WebGPU is not supported in your current environment, but it is necessary to run the WebLLM engine.",
      ),
      "webgpu-unsupported",
    ],
    ["no usable adapter", new Error("Unable to find a compatible GPU."), "webgpu-unsupported"],
    [
      "a worker that cannot be constructed",
      new Error("Failed to construct 'Worker': Script at 'file:///w.js' cannot be accessed from origin 'null'."),
      "worker-failed",
    ],
    [
      "a cause chain",
      new Error("Could not prepare the model", { cause: new TypeError("Failed to fetch") }),
      "network",
    ],
    ["anything else", new Error("Something unexpected happened"), "unknown"],
    ["a non-error value", 42, "unknown"],
  ];

  it.each(cases)("classifies %s", (_label, err, code) => {
    expect(classifyLoadError(err).code).toBe(code);
  });

  it("keeps a WebLlmLoadError's own code and returns the raw text as detail", () => {
    expect(classifyLoadError(new WebLlmLoadError("storage-full", "Disk full while caching shard 3"))).toEqual({
      code: "storage-full",
      detail: "Disk full while caching shard 3",
    });
    expect(classifyLoadError(new TypeError("Failed to fetch"))).toEqual({
      code: "network",
      detail: "TypeError: Failed to fetch",
    });
    expect(classifyLoadError(undefined)).toEqual({ code: "unknown" });
  });

  it("tells cancellations apart from failures", () => {
    expect(isAbortError(new DOMException("Model loading was cancelled.", "AbortError"))).toBe(true);
    expect(isAbortError(new Error("AbortError"))).toBe(false);
    expect(isAbortError("AbortError")).toBe(false);
    expect(isAbortError(null)).toBe(false);
  });

  it("gives load errors harness error kinds", () => {
    const network = new WebLlmLoadError("network", "Failed to fetch");
    expect(network).toBeInstanceOf(ModelRequestError);
    expect(network.kind).toBe("unreachable");
    // Never raised by the adapter (the app tells it apart by the download progress), but a server
    // out of reach is the same kind of failure.
    expect(new WebLlmLoadError("unreachable", "x").kind).toBe("unreachable");
    expect(new WebLlmLoadError("shader-f16-unsupported", "x").kind).toBe("invalid");
    expect(new WebLlmLoadError("out-of-memory", "x").kind).toBe("server");
    expect(new WebLlmLoadError("worker-failed", "x", { kind: "unreachable" }).kind).toBe("unreachable");
    // Not retried: the files are gone from the server until the page reloads.
    expect(new WebLlmLoadError("app-updated", "x").kind).toBe("invalid");
  });
});

// ---------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------

describe("WebLLM presets", () => {
  it("derives each preset's fit from its VRAM", () => {
    expect(fitForVramMB(711)).toBe("light");
    expect(fitForVramMB(1700)).toBe("light");
    expect(fitForVramMB(1701)).toBe("standard");
    expect(fitForVramMB(2600)).toBe("standard");
    expect(fitForVramMB(2601)).toBe("heavy");
    for (const preset of WEBLLM_PRESETS) expect(preset.fit, preset.id).toBe(fitForVramMB(preset.vramMB));
    expect(getWebLlmPreset("Qwen3.5-0.8B-q4f16_1-MLC")?.fit).toBe("light");
    expect(getWebLlmPreset(DEFAULT_WEBLLM_MODEL)?.fit).toBe("standard");
    expect(getWebLlmPreset("Hermes-3-Llama-3.1-8B-q4f16_1-MLC")?.fit).toBe("heavy");
  });

  it("keeps hidden presets out of lists, and resolves an FP32 build to its preset", () => {
    const hidden = WEBLLM_PRESETS.filter((p) => p.hidden).map((p) => p.id);
    expect(hidden).toEqual(["Qwen3.5-0.8B-q4f16_1-MLC", "Qwen3-4B-q4f16_1-MLC"]);
    expect(VISIBLE_WEBLLM_PRESETS.some((p) => p.hidden)).toBe(false);
    expect(VISIBLE_WEBLLM_PRESETS).toHaveLength(WEBLLM_PRESETS.length - hidden.length);
    expect(visiblePresetIdFor("gemma-2-2b-it-q4f32_1-MLC")).toBe(DEFAULT_WEBLLM_MODEL);
    expect(visiblePresetIdFor(DEFAULT_WEBLLM_MODEL)).toBe(DEFAULT_WEBLLM_MODEL);
    expect(visiblePresetIdFor("not-a-model")).toBeUndefined();
  });

  it("keeps an FP32 build on its preset, never as a preset of its own (one card per model)", () => {
    const f32Builds = new Set(WEBLLM_PRESETS.flatMap((p) => (p.f32VariantId ? [p.f32VariantId] : [])));
    expect(WEBLLM_PRESETS.filter((p) => f32Builds.has(p.id)).map((p) => p.id)).toEqual([]);
  });

  it("lists Qwen 3.5 0.8B no more; either of its builds still resolves for saved or downloaded copies", () => {
    for (const id of ["Qwen3.5-0.8B-q4f16_1-MLC", "Qwen3.5-0.8B-q4f32_1-MLC"]) {
      expect(VISIBLE_WEBLLM_PRESETS.some((p) => p.id === id), id).toBe(false);
      expect(getWebLlmPreset(id)?.id, id).toBe("Qwen3.5-0.8B-q4f16_1-MLC");
      expect(visiblePresetIdFor(id), id).toBeUndefined();
    }
  });

  it("lists Qwen 3.5 4B in place of Qwen 3 4B, which still resolves for saved or downloaded copies", () => {
    expect(VISIBLE_WEBLLM_PRESETS.some((p) => p.id === "Qwen3.5-4B-q4f16_1-MLC")).toBe(true);
    expect(VISIBLE_WEBLLM_PRESETS.some((p) => p.id === "Qwen3-4B-q4f16_1-MLC")).toBe(false);
    expect(getWebLlmPreset("Qwen3-4B-q4f16_1-MLC")?.id).toBe("Qwen3-4B-q4f16_1-MLC");
    expect(getWebLlmPreset("Qwen3.5-4B-q4f32_1-MLC")?.id).toBe("Qwen3.5-4B-q4f16_1-MLC");
  });

  it("features Gemma 2 2B (recommended), Qwen 3.5 2B (thinking) and Gemma 3 1B (lightest), in that order", () => {
    expect(FEATURED_WEBLLM_PRESET_IDS).toEqual([
      DEFAULT_WEBLLM_MODEL,
      "Qwen3.5-2B-q4f16_1-MLC",
      "gemma3-1b-it-q4f16_1-MLC",
    ]);
    expect(FEATURED_WEBLLM_PRESETS.map((p) => p.id)).toEqual(FEATURED_WEBLLM_PRESET_IDS);
    expect(
      WEBLLM_PRESETS.filter((p) => p.featured)
        .map((p) => p.id)
        .sort(),
    ).toEqual([...FEATURED_WEBLLM_PRESET_IDS].sort());
    expect(WEBLLM_PRESETS.filter((p) => p.recommended).map((p) => p.id)).toEqual([DEFAULT_WEBLLM_MODEL]);
    expect(FEATURED_WEBLLM_PRESETS[1]?.features).toContain("thinking");
    const lightestFirst = [...FEATURED_WEBLLM_PRESETS].sort((a, b) => a.vramMB - b.vramMB);
    expect(lightestFirst[0]?.id).toBe("gemma3-1b-it-q4f16_1-MLC");
  });

  it("matches the web-llm catalog for FP32 builds and their VRAM", () => {
    const catalog = new Map(prebuiltAppConfig.model_list.map((m) => [m.model_id, m]));
    for (const preset of WEBLLM_PRESETS) {
      if (!preset.f32VariantId) {
        expect(preset.f32VramMB, preset.id).toBeUndefined();
        continue;
      }
      const record = catalog.get(preset.f32VariantId);
      expect(record, preset.f32VariantId).toBeDefined();
      expect(preset.f32VramMB, preset.id).toBe(Math.round(record?.vram_required_MB ?? Number.NaN));
    }
  });

  it("recommends a light model for phones and low-memory devices, Gemma 2 2B elsewhere", () => {
    expect(recommendPreset()).toBe(DEFAULT_WEBLLM_MODEL);
    expect(recommendPreset({ deviceMemoryGB: 8 })).toBe(DEFAULT_WEBLLM_MODEL);
    expect(recommendPreset({ coarsePointer: true })).toBe("gemma3-1b-it-q4f16_1-MLC");
    expect(recommendPreset({ deviceMemoryGB: 4 })).toBe("gemma3-1b-it-q4f16_1-MLC");
    expect(recommendPreset({ deviceMemoryGB: 2, coarsePointer: false })).toBe("gemma3-1b-it-q4f16_1-MLC");
    // Gemma 3 1B has no FP32 build, so a phone without shader-f16 gets Gemma 2 2B's.
    expect(recommendPreset({ coarsePointer: true, hasShaderF16: false })).toBe(DEFAULT_WEBLLM_MODEL);
    expect(recommendPreset({ deviceMemoryGB: 0 })).toBe(DEFAULT_WEBLLM_MODEL);
    expect(recommendPreset({ deviceMemoryGB: Number.NaN })).toBe(DEFAULT_WEBLLM_MODEL);
    expect(recommendPreset({ hasShaderF16: false })).toBe(DEFAULT_WEBLLM_MODEL);
  });

  it("never recommends a hidden preset or one the GPU cannot run", () => {
    for (const coarsePointer of [false, true]) {
      for (const deviceMemoryGB of [undefined, 1, 4, 8]) {
        for (const hasShaderF16 of [true, false, null, undefined]) {
          const id = recommendPreset({
            coarsePointer,
            hasShaderF16,
            ...(deviceMemoryGB !== undefined ? { deviceMemoryGB } : {}),
          });
          const preset = VISIBLE_WEBLLM_PRESETS.find((p) => p.id === id);
          expect(preset, id).toBeDefined();
          const support = hasShaderF16 === false ? GPU_NO_F16 : GPU_F16;
          expect(presetAvailability(preset!, support).ok).toBe(true);
        }
      }
    }
  });

  it("says whether a preset can load and which build to load", () => {
    const gemma2 = getWebLlmPreset(DEFAULT_WEBLLM_MODEL)!;
    const gemma3 = getWebLlmPreset("gemma3-1b-it-q4f16_1-MLC")!;
    // A preset whose own build is FP32 (none is listed today) loads as itself on any GPU.
    const f32Only = { ...gemma2, id: "gemma-2-2b-it-q4f32_1-MLC" };
    delete (f32Only as { f32VariantId?: string }).f32VariantId;
    expect(presetAvailability(gemma2, null)).toEqual({ ok: false, reason: "checking" });
    expect(presetAvailability(gemma2, undefined)).toEqual({ ok: false, reason: "checking" });
    expect(presetAvailability(gemma2, NO_GPU)).toEqual({ ok: false, reason: "no-webgpu" });
    expect(presetAvailability(gemma2, GPU_F16)).toEqual({ ok: true, loadId: DEFAULT_WEBLLM_MODEL });
    expect(presetAvailability(gemma2, GPU_NO_F16)).toEqual({ ok: true, loadId: "gemma-2-2b-it-q4f32_1-MLC" });
    expect(presetAvailability(gemma3, GPU_NO_F16)).toEqual({ ok: false, reason: "no-f16" });
    expect(presetAvailability(gemma3, { supported: true })).toEqual({ ok: true, loadId: "gemma3-1b-it-q4f16_1-MLC" });
    expect(presetAvailability(f32Only, GPU_NO_F16)).toEqual({ ok: true, loadId: "gemma-2-2b-it-q4f32_1-MLC" });
  });

  it("agrees with resolveLoadableModelId whenever a preset can load", () => {
    for (const support of [GPU_F16, GPU_NO_F16, { supported: true } satisfies WebGpuSupport]) {
      for (const preset of WEBLLM_PRESETS) {
        const availability = presetAvailability(preset, support);
        if (availability.ok) expect(availability.loadId, preset.id).toBe(resolveLoadableModelId(preset.id, support));
      }
    }
  });
});

// ---------------------------------------------------------------------------
// Cache probe
// ---------------------------------------------------------------------------

describe("probeModelCache", () => {
  const base = (id: string) => `https://huggingface.co/mlc-ai/${id}/resolve/main/`;
  const SHARDS: ReadonlyArray<readonly [string, number]> = [
    ["params_shard_0.bin", 1000],
    ["params_shard_1.bin", 2000],
    ["params_shard_2.bin", 3000],
  ];
  const COMPLETE = DEFAULT_WEBLLM_MODEL;
  const PARTIAL = "Qwen3.5-0.8B-q4f16_1-MLC";
  const MANIFEST_ONLY = "Qwen3.5-2B-q4f16_1-MLC";
  const MISSING = "gemma3-1b-it-q4f16_1-MLC";
  const IDS = [COMPLETE, PARTIAL, MANIFEST_ONLY, MISSING];

  function manifestOf(id: string): Record<string, unknown> {
    return {
      [`${base(id)}tensor-cache.json`]: { records: SHARDS.map(([dataPath, nbytes]) => ({ dataPath, nbytes })) },
    };
  }

  function shardsOf(id: string, count: number): Record<string, unknown> {
    return Object.fromEntries(SHARDS.slice(0, count).map(([dataPath]) => [`${base(id)}${dataPath}`, true]));
  }

  function fakeCacheStorage(
    entries: Record<string, unknown>,
    options: { cacheName?: string; brokenJson?: readonly string[] } = {},
  ): CacheStorageLike {
    return {
      keys: async () => [options.cacheName ?? "webllm/model"],
      open: async () => ({
        keys: async () => Object.keys(entries).map((url) => ({ url })),
        match: async (url: string) =>
          url in entries
            ? {
                json: async () => {
                  if (options.brokenJson?.includes(url)) throw new SyntaxError("Unexpected end of JSON input");
                  return entries[url];
                },
              }
            : undefined,
      }),
    };
  }

  const entries = {
    ...manifestOf(COMPLETE),
    ...shardsOf(COMPLETE, 3),
    ...manifestOf(PARTIAL),
    ...shardsOf(PARTIAL, 1),
    ...manifestOf(MANIFEST_ONLY),
  };

  it("reports complete, partial and missing downloads", async () => {
    expect(await probeModelCache(IDS, fakeCacheStorage(entries))).toEqual({
      [COMPLETE]: { cached: true, bytes: 6000, totalBytes: 6000 },
      [PARTIAL]: { cached: false, partialBytes: 1000, totalBytes: 6000 },
      [MANIFEST_ONLY]: { cached: false, totalBytes: 6000 },
      [MISSING]: { cached: false },
    });
  });

  it("does not let one broken manifest hide the other models", async () => {
    const broken = `${base(PARTIAL)}tensor-cache.json`;
    const report = await probeModelCache(IDS, fakeCacheStorage(entries, { brokenJson: [broken] }));
    expect(report[PARTIAL]).toEqual({ cached: false });
    expect(report[COMPLETE]).toEqual({ cached: true, bytes: 6000, totalBytes: 6000 });
  });

  it("never throws: unusable Cache Storage reports nothing cached", async () => {
    const nothing = Object.fromEntries(IDS.map((id) => [id, { cached: false }]));
    const throwingKeys: CacheStorageLike = {
      keys: () => Promise.reject(new DOMException("The operation is insecure.", "SecurityError")),
      open: () => Promise.reject(new Error("unreachable")),
    };
    const throwingOpen: CacheStorageLike = {
      keys: async () => ["webllm/model"],
      open: () => Promise.reject(new Error("Cache Storage is disabled")),
    };
    expect(await probeModelCache(IDS, throwingKeys)).toEqual(nothing);
    expect(await probeModelCache(IDS, throwingOpen)).toEqual(nothing);
    expect(await probeModelCache(IDS, fakeCacheStorage(entries, { cacheName: "other-cache" }))).toEqual(nothing);
  });

  it.skipIf(typeof caches !== "undefined")("falls back to the global Cache Storage, absent in Node", async () => {
    expect(await probeModelCache([COMPLETE])).toEqual({ [COMPLETE]: { cached: false } });
    expect(await probeModelCache([COMPLETE], null)).toEqual({ [COMPLETE]: { cached: false } });
  });
});

// ---------------------------------------------------------------------------
// Exact speeds from usage.extra
// ---------------------------------------------------------------------------

describe("WebLLM usage speeds", () => {
  const EXTRA = {
    prefill_tokens_per_s: 812.5,
    decode_tokens_per_s: 41.25,
    time_to_first_token_s: 0.25,
    e2e_latency_s: 0.75,
    time_per_output_token_s: 0.024,
  };
  const SPEED = { prefillTps: 812.5, decodeTps: 41.25, ttftMs: 250, e2eMs: 750 };
  const rawUsage = () => ({ prompt_tokens: 812, completion_tokens: 31, extra: { ...EXTRA } });

  it("passes usage.extra through on streamed replies (the final chunk has no choices)", async () => {
    const usage = rawUsage();
    const requests: Array<Record<string, unknown>> = [];
    const engine = fakeEngine({
      create: async (request) => {
        requests.push(request);
        return streamOf([
          { choices: [{ delta: { content: "Hello" }, finish_reason: null }] },
          { choices: [{ delta: { content: " there" }, finish_reason: "stop" }] },
          { choices: [], usage },
        ]);
      },
    });
    const adapter = createWebLlmAdapter({ engine });
    const reply = await adapter.send(userRequest("hi"), { onText: () => undefined });

    expect(requests[0]?.stream_options).toEqual({ include_usage: true });
    expect(reply.text).toBe("Hello there");
    expect(reply.usage).toEqual({ inputTokens: 812, outputTokens: 31 });
    expect(reply.providerUsage).toEqual(usage);
    expect(reply.providerUsage?.extra).not.toBe(usage.extra);
    expect(readWebLlmSpeed(reply.providerUsage)).toEqual(SPEED);
  });

  it("passes usage.extra through on non-streamed replies", async () => {
    const usage = rawUsage();
    const engine = fakeEngine({
      create: async () => ({ choices: [{ message: { content: "Done" }, finish_reason: "stop" }], usage }),
    });
    const reply = await createWebLlmAdapter({ engine }).send(userRequest("hi"));
    expect(reply.text).toBe("Done");
    expect(reply.providerUsage).toEqual(usage);
    expect(readWebLlmSpeed(reply.providerUsage)).toEqual(SPEED);
  });

  it("hands generateText's usage to onUsage with the provider usage attached", async () => {
    const usage = rawUsage();
    const reports: WebLlmUsageReport[] = [];
    const engine = fakeEngine({
      create: async () => ({ choices: [{ message: { content: "- ERROR found" }, finish_reason: "stop" }], usage }),
    });
    const adapter = createWebLlmAdapter({ engine });
    const text = await adapter.generateText!({
      system: "s",
      prompt: "p",
      maxOutputTokens: 64,
      onUsage: (report) => reports.push(report),
    });
    expect(text).toBe("- ERROR found");
    expect(reports).toHaveLength(1);
    expect(reports[0]).toMatchObject({ inputTokens: 812, outputTokens: 31 });
    expect(readWebLlmSpeed(reports[0])).toEqual(SPEED);
  });

  it("reads speeds defensively", () => {
    expect(readWebLlmSpeed(undefined)).toBeNull();
    expect(readWebLlmSpeed({ prompt_tokens: 3 })).toBeNull();
    expect(
      readWebLlmSpeed({ extra: { decode_tokens_per_s: Number.NaN, prefill_tokens_per_s: -1, e2e_latency_s: 0 } }),
    ).toBeNull();
    expect(
      readWebLlmSpeed({ extra: { decode_tokens_per_s: Number.POSITIVE_INFINITY, prefill_tokens_per_s: 10 } }),
    ).toEqual({ prefillTps: 10 });
    expect(readWebLlmSpeed({ providerUsage: { extra: { decode_tokens_per_s: 20 } } })).toEqual({ decodeTps: 20 });
  });
});

// ---------------------------------------------------------------------------
// WebGPU check timeout, lost GPU device
// ---------------------------------------------------------------------------

describe("checkWebGpuSupport", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("gives up after 10 s when requestAdapter() never answers", async () => {
    vi.useFakeTimers();
    vi.stubGlobal("navigator", { gpu: { requestAdapter: () => new Promise<never>(() => undefined) } });
    let result: WebGpuSupport | undefined;
    void checkWebGpuSupport().then((support) => {
      result = support;
    });
    await vi.advanceTimersByTimeAsync(WEBGPU_ADAPTER_TIMEOUT_MS - 1);
    expect(result).toBeUndefined();
    await vi.advanceTimersByTimeAsync(1);
    expect(result).toEqual({ supported: false, reason: "WebGPU adapter request timed out after 10 s" });
    expect(WEBGPU_ADAPTER_TIMEOUT_MS).toBe(10_000);
    expect(WEBGPU_ADAPTER_TIMEOUT_REASON).toBe("WebGPU adapter request timed out after 10 s");
  });

  it("reports an adapter that answers in time and leaves no timer behind", async () => {
    vi.useFakeTimers();
    const adapter = { info: { vendor: "acme", architecture: "gen9" }, features: new Set(["shader-f16"]) };
    vi.stubGlobal("navigator", { gpu: { requestAdapter: async () => adapter } });
    await expect(checkWebGpuSupport()).resolves.toEqual({ supported: true, adapterName: "acme gen9", hasShaderF16: true });
    expect(vi.getTimerCount()).toBe(0);
    vi.stubGlobal("navigator", { gpu: { requestAdapter: async () => null } });
    await expect(checkWebGpuSupport()).resolves.toMatchObject({ supported: false });
    vi.stubGlobal("navigator", {
      gpu: {
        requestAdapter: () => {
          throw new Error("boom");
        },
      },
    });
    await expect(checkWebGpuSupport()).resolves.toEqual({ supported: false, reason: "boom" });
    expect(vi.getTimerCount()).toBe(0);
  });
});

describe("WebLLM: a GPU device lost during a reply", () => {
  /** web-llm's DeviceLostError (its message also mentions "context length" and "out of memory"). */
  function deviceLostError(): Error {
    const err = new Error(
      "The WebGPU device was lost while loading the model. This issue often occurs due to running out of memory (OOM). To resolve this, try reloading with a model that has fewer parameters or uses a smaller context length.",
    );
    err.name = "DeviceLostError";
    return err;
  }

  it("still retries other engine failures and keeps their classification", async () => {
    const create = vi.fn(async () => {
      throw new Error("Worker crashed while generating");
    });
    const adapter = createWebLlmAdapter({ engine: fakeEngine({ create }) });
    const err = await rejectionOf(withRetry(() => adapter.send(userRequest("hi")), { baseDelayMs: 50 }));
    expect(create).toHaveBeenCalledTimes(3);
    expect((err as ModelRequestError).kind).toBe("server");
    expect(isWebGpuDeviceLost(err)).toBe(false);
    const overflow = await rejectionOf(
      createWebLlmAdapter({
        engine: fakeEngine({
          create: async () => {
            throw new Error("Prompt tokens exceed the context window size");
          },
        }),
      }).send(userRequest("hi")),
    );
    expect((overflow as ModelRequestError).kind).toBe("context_overflow");
  });

  it("recognises lost devices by name, wording or cause, and nothing else", () => {
    expect(isWebGpuDeviceLost(deviceLostError())).toBe(true);
    expect(isWebGpuDeviceLost({ name: "GPUDeviceLostInfo", message: "" })).toBe(true);
    expect(isWebGpuDeviceLost("Device lost")).toBe(true);
    expect(isWebGpuDeviceLost(new Error("outer", { cause: new Error("DXGI_ERROR_DEVICE_REMOVED") }))).toBe(true);
    expect(isWebGpuDeviceLost(new Error("Out of memory"))).toBe(false);
    expect(isWebGpuDeviceLost(new Error("The WebLLM model was unloaded while this request was running."))).toBe(false);
    expect(isWebGpuDeviceLost(null)).toBe(false);
    expect(isWebGpuDeviceLost(42)).toBe(false);
  });

  it("makes a device lost while loading non-retryable too", () => {
    expect(new WebLlmLoadError("device-lost", "x").kind).toBe("invalid");
  });
});

// ---------------------------------------------------------------------------
// Language rule for the latest message
// ---------------------------------------------------------------------------

describe("detectLanguageDirective", () => {
  const HEBREW_RULE =
    "LANGUAGE RULE: The user's latest message is in Hebrew (עברית). Reply ONLY in natural Hebrew (עברית) for this turn (ignore languages used in earlier turns). Never reply in Chinese and never repeat or echo the user's message. (Inside <think>, you may think briefly in English or Hebrew.)";
  const ENGLISH_RULE =
    "LANGUAGE RULE: The user's latest message is in English. Reply ONLY in English for this turn (ignore languages used in earlier turns). Never reply in Chinese.";

  it("keeps the Hebrew rule word for word", () => {
    expect(detectLanguageDirective("היי אחי, זה עבד?")).toBe(HEBREW_RULE);
  });

  it("names Russian explicitly, like Hebrew", () => {
    const rule = detectLanguageDirective("Привет! Почему упал pg-prod-eu-01? Объясни всё.");
    expect(rule).toBe(HEBREW_RULE.replaceAll("Hebrew", "Russian").replaceAll("עברית", "русский"));
    expect(rule).toContain("The user's latest message is in Russian (русский)");
    expect(rule).toContain("Reply ONLY in natural Russian");
  });

  it("makes the Arabic rule as explicit as the Hebrew one", () => {
    const rule = detectLanguageDirective("مرحبا كيف حالك");
    expect(rule).toBe(HEBREW_RULE.replaceAll("Hebrew", "Arabic").replaceAll("עברית", "العربية"));
    expect(rule).toContain("Never reply in Chinese");
  });

  it("uses a generic same-language rule for other Cyrillic and Arabic-script languages", () => {
    for (const text of [
      "Привіт, що сталося з базою?", // Ukrainian
      "Што здарылася ў лагах?", // Belarusian
      "Шта се десило? Љубазно молим", // Serbian
      "سلام، چطور می‌توانم کمک کنم؟", // Persian
      "یہ کیا ہے؟", // Urdu
    ]) {
      const rule = detectLanguageDirective(text);
      expect(rule, text).toContain("Reply ONLY in the language of the user's latest message");
      expect(rule, text).not.toMatch(/Russian|Arabic|English/);
    }
  });

  it("keeps English for plain Latin text and stays generic for accented Latin languages", () => {
    expect(detectLanguageDirective("What caused the outage?")).toBe(ENGLISH_RULE);
    expect(detectLanguageDirective("¿Qué causó la caída?")).toContain("the language of the user's latest message");
    expect(detectLanguageDirective("Ça marche ?")).toContain("the language of the user's latest message");
  });

  it("gives no rule for Chinese, Japanese, Korean or text without letters", () => {
    expect(detectLanguageDirective("你好，请帮我分析日志")).toBe("");
    expect(detectLanguageDirective("これは何ですか? OK")).toBe("");
    expect(detectLanguageDirective("안녕하세요 hello")).toBe("");
    expect(detectLanguageDirective("   ")).toBe("");
    expect(detectLanguageDirective("12345 !!")).toBe("");
  });

  it("checks scripts in order: Hebrew, Arabic, Cyrillic, then Latin", () => {
    expect(detectLanguageDirective("שלום مرحبا")).toContain("Hebrew");
    expect(detectLanguageDirective("مرحبا Привет")).toContain("(العربية)");
    expect(detectLanguageDirective("Привет, what's up?")).toContain("(русский)");
  });
});
