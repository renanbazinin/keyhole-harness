import { ModelRequestError } from "../core/errors.js";
import {
  createThinkStreamFilter,
  extractThinkingAndText,
  stripThinkTags,
} from "../core/thinking.js";
import { parseToolCallsFromText } from "../core/tool-parser.js";
import { isChunkLoadError, isOffline } from "./chunk-load.js";

export { stripThinkTags };
import type {
  GenerateText,
  GenerateTextUsage,
  ModelAdapter,
  ModelCapabilities,
  ModelErrorKind,
  ModelReply,
  ModelRequest,
  ModelUsage,
  SendHooks,
  ToolCall,
  ToolDeclaration,
} from "../core/types.js";

/** Why loading an in-browser (WebGPU) model failed. */
export type LoadErrorCode =
  | "webgpu-unsupported"
  | "shader-f16-unsupported"
  | "out-of-memory"
  | "device-lost"
  /**
   * The download broke off after some weights arrived (the saved parts are kept). `classifyLoadError`
   * gives this for every network failure; the app makes it "unreachable" when none had arrived.
   */
  | "network"
  /** A network failure before any weights arrived: the download server could not be reached. */
  | "unreachable"
  | "storage-full"
  | "worker-failed"
  /**
   * The app's own code for loading models could not be fetched: a newer version was deployed since
   * this page opened, and the old files are gone. Trying again in this page fails again; reloading
   * the page helps.
   */
  | "app-updated"
  | "unknown";

/** A code a UI can translate, with the raw technical message as `detail`. */
export type CodedError<C extends string> = {
  code: C;
  /** Raw technical message (English, from the browser / server / library). */
  detail?: string;
  params?: Record<string, string | number>;
};

/** What a preset is good at (the UI shows each as a translated badge). */
export type WebLlmModelFeature = "thinking" | "multilingual" | "tools" | "code" | "fast";

/**
 * How demanding a build is, derived from its VRAM needs (`fitForVramMB`). The UI translates it:
 * "light" → "Runs on phones and older laptops", "standard" → "Runs on most laptops",
 * "heavy" → "Needs a strong GPU".
 */
export type WebLlmPresetFit = "light" | "standard" | "heavy";

/** One curated WebLLM build: its id, sizes and the hints the model picker shows. */
export type WebLlmPreset = {
  id: string;
  /** English long name (Nerd Mode, logs). Localized UIs show `shortName` plus copy chosen by `id`, `features` and `fit`. */
  label: string;
  /** Compact display name for pills, cards and message footers (e.g. "Gemma 2 2B"). */
  shortName: string;
  /** English tag, kept for compatibility. */
  tag: string;
  /** English, kept for compatibility (format `vramMB` in the UI instead). */
  vramLabel: string;
  /** English, kept for compatibility (format `downloadMB` in the UI instead). */
  sizeLabel: string;
  vramMB: number;
  /** Approximate one-time download size in MB. */
  downloadMB: number;
  contextTokens: number;
  lowResource: boolean;
  recommended?: boolean;
  /** Shown as a featured card on the onboarding launcher (`FEATURED_WEBLLM_PRESETS` holds the order). */
  featured?: boolean;
  /**
   * Left out of model lists (standalone FP32 builds, and retired presets kept so saved or downloaded
   * copies still load). `getWebLlmPreset` still resolves its id (to the listed preset it is the FP32
   * build of, or to itself) and `visiblePresetIdFor` maps an FP32 build to that preset's id.
   */
  hidden?: boolean;
  /** Hardware fit derived from `vramMB`. */
  fit: WebLlmPresetFit;
  /** English one-liner, kept for compatibility (the UI translates by `id`, `features` and `fit`). */
  pitch: string;
  features: readonly WebLlmModelFeature[];
  /** FP32-shader build of the same model for GPUs without WebGPU `shader-f16`. */
  f32VariantId?: string;
  /** VRAM (MB) the FP32 build needs (web-llm catalog): the numbers to show on GPUs without `shader-f16`. */
  f32VramMB?: number;
  /** English, kept for compatibility. */
  description: string;
};

/**
 * Default browser model: Google Gemma 2 2B, a light all-rounder (~1.9 GB VRAM with _cs1k WebGPU
 * chunks). It was trained mostly on English. Like every in-browser model here it is weak in Hebrew
 * (Hebrew benchmarks put it far behind 7-9B models), so no label offers it as a Hebrew model.
 */
export const DEFAULT_WEBLLM_MODEL = "gemma-2-2b-it-q4f16_1-MLC";

/** The lightest featured model, recommended for phones and low-memory devices. */
const LIGHTEST_WEBLLM_MODEL = "Qwen3.5-0.8B-q4f16_1-MLC";

/** VRAM (MB) at or below which a build counts as "light" (phones, older laptops). */
const LIGHT_MAX_VRAM_MB = 1700;
/** VRAM (MB) at or below which a build counts as "standard" (most laptops). */
const STANDARD_MAX_VRAM_MB = 2600;

/** Hardware fit of a build that needs `vramMB` of GPU memory: ≤ 1.7 GB light, ≤ 2.6 GB standard, else heavy. */
export function fitForVramMB(vramMB: number): WebLlmPresetFit {
  if (vramMB <= LIGHT_MAX_VRAM_MB) return "light";
  if (vramMB <= STANDARD_MAX_VRAM_MB) return "standard";
  return "heavy";
}

/**
 * Curated presets verified against `@mlc-ai/web-llm` `prebuiltAppConfig.model_list`.
 * All models run in a dedicated Web Worker with a safe 4,096 KV-cache ceiling.
 */
const PRESET_SPECS: readonly Omit<WebLlmPreset, "fit">[] = [
  {
    id: "gemma-2-2b-it-q4f16_1-MLC",
    shortName: "Gemma 2 2B",
    downloadMB: 1400,
    featured: true,
    pitch: "All-rounder · works best in English",
    features: [],
    f32VariantId: "gemma-2-2b-it-q4f32_1-MLC",
    f32VramMB: 2509,
    label: "Gemma 2 2B Instruct (Recommended)",
    tag: "All-Rounder",
    vramLabel: "~1.9 GB VRAM",
    sizeLabel: "~1.4 GB download",
    vramMB: 1895,
    contextTokens: 4096,
    lowResource: true,
    recommended: true,
    description: "Light general-purpose model, trained mostly on English.",
  },
  {
    id: "gemma3-1b-it-q4f16_1-MLC",
    shortName: "Gemma 3 1B",
    downloadMB: 600,
    pitch: "Ultra-light · quick answers on any laptop",
    features: ["fast"],
    label: "Gemma 3 1B Instruct (Ultra-Light)",
    tag: "Ultra-Light 0.7GB",
    vramLabel: "~0.7 GB VRAM",
    sizeLabel: "~0.6 GB download",
    vramMB: 711,
    contextTokens: 4096,
    lowResource: true,
    description: "Fastest load and smoothest inference on laptops or integrated GPUs.",
  },
  {
    id: "Qwen3.5-0.8B-q4f16_1-MLC",
    shortName: "Qwen 3.5 0.8B",
    downloadMB: 600,
    featured: true,
    pitch: "Smallest download · shows its thinking",
    features: ["thinking", "fast"],
    f32VariantId: "Qwen3.5-0.8B-q4f32_1-MLC",
    f32VramMB: 1894,
    label: "Qwen 3.5 0.8B (Ultra-Light Thinking)",
    tag: "Thinking 0.8B",
    vramLabel: "~1.6 GB VRAM",
    sizeLabel: "~0.6 GB download",
    vramMB: 1629,
    contextTokens: 4096,
    lowResource: true,
    description: "Tiny Qwen 3.5 reasoning model with live <think> trace (language-locked by harness).",
  },
  {
    id: "Qwen3.5-0.8B-q4f32_1-MLC",
    shortName: "Qwen 3.5 0.8B (f32)",
    downloadMB: 600,
    hidden: true,
    pitch: "Thinking model for GPUs without FP16 shaders",
    features: ["thinking", "fast"],
    label: "Qwen 3.5 0.8B (No-FP16 GPU)",
    tag: "f32 Compat",
    vramLabel: "~1.9 GB VRAM",
    sizeLabel: "~0.6 GB download",
    vramMB: 1894,
    contextTokens: 4096,
    lowResource: true,
    description: "FP32-shader Qwen 3.5 0.8B for older GPUs without WebGPU shader-f16 support.",
  },
  {
    id: "Qwen3.5-2B-q4f16_1-MLC",
    shortName: "Qwen 3.5 2B",
    downloadMB: 1400,
    featured: true,
    pitch: "Smarter reasoning · live thinking steps",
    features: ["thinking"],
    f32VariantId: "Qwen3.5-2B-q4f32_1-MLC",
    f32VramMB: 2592,
    label: "Qwen 3.5 2B (Compact Thinking)",
    tag: "Thinking 2B",
    vramLabel: "~2.2 GB VRAM",
    sizeLabel: "~1.4 GB download",
    vramMB: 2245,
    contextTokens: 4096,
    lowResource: false,
    description: "Compact Qwen 3.5 2B reasoning model with live <think> stream.",
  },
  {
    id: "Hermes-3-Llama-3.2-3B-q4f16_1-MLC",
    shortName: "Hermes 3 3B",
    downloadMB: 1800,
    pitch: "Reliable tool calling for file analysis",
    features: ["tools"],
    f32VariantId: "Hermes-3-Llama-3.2-3B-q4f32_1-MLC",
    f32VramMB: 2952,
    label: "Hermes 3 Llama 3.2 3B (Tools)",
    tag: "Tool Calling",
    vramLabel: "~2.3 GB VRAM",
    sizeLabel: "~1.8 GB download",
    vramMB: 2264,
    contextTokens: 4096,
    lowResource: true,
    description: "Tuned for <tool_call> JSON schemas and harness tool loops without Chinese drift.",
  },
  {
    id: "gemma-4-E2B-it-q4f16_1-MLC",
    shortName: "Gemma 4 E2B",
    downloadMB: 2300,
    pitch: "Newest Gemma edge model · trained on many languages",
    features: ["multilingual"],
    f32VariantId: "gemma-4-E2B-it-q4f32_1-MLC",
    f32VramMB: 3863,
    label: "Gemma 4 E2B Instruct (Edge)",
    tag: "Gemma 4 Edge",
    vramLabel: "~3.4 GB VRAM",
    sizeLabel: "~2.3 GB download",
    vramMB: 3387,
    contextTokens: 4096,
    lowResource: false,
    description: "Newer Gemma 4 edge model, trained on many languages (_cs512 safe chunks).",
  },
  {
    id: "Llama-3.2-3B-Instruct-q4f16_1-MLC",
    shortName: "Llama 3.2 3B",
    downloadMB: 1800,
    pitch: "Crisp English instruction following",
    features: [],
    f32VariantId: "Llama-3.2-3B-Instruct-q4f32_1-MLC",
    f32VramMB: 2952,
    label: "Llama 3.2 3B Instruct",
    tag: "English Chat",
    vramLabel: "~2.3 GB VRAM",
    sizeLabel: "~1.8 GB download",
    vramMB: 2264,
    contextTokens: 4096,
    lowResource: true,
    description: "Meta compact 3B model with crisp English instruction following and low latency.",
  },
  {
    id: "Qwen3-4B-q4f16_1-MLC",
    shortName: "Qwen 3 4B",
    downloadMB: 2400,
    // Replaced in lists by Qwen 3.5 4B; kept so a saved or downloaded copy still loads and can be removed.
    hidden: true,
    pitch: "Coding & logic with optional thinking",
    features: ["thinking", "code"],
    f32VariantId: "Qwen3-4B-q4f32_1-MLC",
    f32VramMB: 4328,
    label: "Qwen 3 4B (Coding & Logic)",
    tag: "Coding + Logic",
    vramLabel: "~3.4 GB VRAM",
    sizeLabel: "~2.4 GB download",
    vramMB: 3432,
    contextTokens: 4096,
    lowResource: true,
    description: "Strong 4B coding/logic model (thinking disabled & language-locked by harness).",
  },
  {
    id: "Qwen3.5-4B-q4f16_1-MLC",
    shortName: "Qwen 3.5 4B",
    downloadMB: 2260,
    pitch: "Strongest Qwen 3.5 here · shows its thinking",
    features: ["thinking"],
    f32VariantId: "Qwen3.5-4B-q4f32_1-MLC",
    f32VramMB: 4680,
    label: "Qwen 3.5 4B (Thinking)",
    tag: "Thinking 4B",
    vramLabel: "~3.9 GB VRAM",
    sizeLabel: "~2.3 GB download",
    vramMB: 3868,
    contextTokens: 4096,
    lowResource: false,
    description: "Qwen 3.5 4B reasoning model with live <think> stream.",
  },
  {
    id: "Hermes-3-Llama-3.1-8B-q4f16_1-MLC",
    shortName: "Hermes 3 8B",
    downloadMB: 4300,
    pitch: "Most capable · needs a strong GPU (≥ 6 GB)",
    features: ["tools"],
    f32VariantId: "Hermes-3-Llama-3.1-8B-q4f32_1-MLC",
    f32VramMB: 5779,
    label: "Hermes 3 Llama 3.1 8B (Pro)",
    tag: "Native Tools 8B",
    vramLabel: "~4.9 GB VRAM",
    sizeLabel: "~4.3 GB download",
    vramMB: 4876,
    contextTokens: 4096,
    lowResource: false,
    description: "Native function calling 8B model for >= 6 GB discrete or Apple Silicon GPUs.",
  },
  {
    id: "Qwen2.5-Coder-3B-Instruct-q4f16_1-MLC",
    shortName: "Qwen 2.5 Coder 3B",
    downloadMB: 1900,
    pitch: "Code, regex & structured logs specialist",
    features: ["code"],
    f32VariantId: "Qwen2.5-Coder-3B-Instruct-q4f32_1-MLC",
    f32VramMB: 2894,
    label: "Qwen 2.5 Coder 3B Instruct",
    tag: "Code & Logs",
    vramLabel: "~2.5 GB VRAM",
    sizeLabel: "~1.9 GB download",
    vramMB: 2505,
    contextTokens: 4096,
    lowResource: true,
    description: "Code, regex, and structured log specialist (language-locked by harness).",
  },
];

/** Every preset, hidden ones included (use `VISIBLE_WEBLLM_PRESETS` for lists). */
export const WEBLLM_PRESETS: readonly WebLlmPreset[] = PRESET_SPECS.map((spec) => ({
  ...spec,
  fit: fitForVramMB(spec.vramMB),
}));

/** Presets to show in model lists: every preset except hidden ones (catalog order). */
export const VISIBLE_WEBLLM_PRESETS: readonly WebLlmPreset[] = WEBLLM_PRESETS.filter((p) => !p.hidden);

/**
 * The launcher's three picks in display order: Gemma 2 2B (recommended all-rounder), Qwen 3.5 2B
 * (shows its thinking) and Qwen 3.5 0.8B (lightest).
 */
export const FEATURED_WEBLLM_PRESET_IDS: readonly string[] = [
  DEFAULT_WEBLLM_MODEL,
  "Qwen3.5-2B-q4f16_1-MLC",
  LIGHTEST_WEBLLM_MODEL,
];

/** `FEATURED_WEBLLM_PRESET_IDS` resolved to presets, in the same order. */
export const FEATURED_WEBLLM_PRESETS: readonly WebLlmPreset[] = FEATURED_WEBLLM_PRESET_IDS.flatMap((id) => {
  const preset = WEBLLM_PRESETS.find((p) => p.id === id);
  return preset ? [preset] : [];
});

/** The preset with this id, or the preset whose FP32 build (`f32VariantId`) it is. */
export function getWebLlmPreset(modelId: string): WebLlmPreset | undefined {
  return WEBLLM_PRESETS.find((p) => p.id === modelId || p.f32VariantId === modelId);
}

/**
 * The listed preset that loads `modelId`: the preset itself when it is visible, otherwise the
 * visible preset whose FP32 build it is (maps a saved hidden "…q4f32…" selection back to its card).
 */
export function visiblePresetIdFor(modelId: string): string | undefined {
  const exact = WEBLLM_PRESETS.find((p) => p.id === modelId);
  if (exact && !exact.hidden) return exact.id;
  return VISIBLE_WEBLLM_PRESETS.find((p) => p.f32VariantId === modelId)?.id;
}

/** Qwen 3 / Qwen 3.5 / SmolLM3 builds emit `<think>` reasoning. */
export function isThinkingModelId(modelId: string): boolean {
  return /qwen3|smollm3/i.test(modelId);
}

/**
 * The WebLLM model id to actually load for a preset: GPUs without the WebGPU `shader-f16` feature
 * cannot run `q4f16` builds, so the FP32-shader variant is used when one exists.
 */
export function resolveLoadableModelId(presetId: string, support?: WebGpuSupport | null): string {
  const preset = WEBLLM_PRESETS.find((p) => p.id === presetId);
  if (preset?.f32VariantId && support?.supported && support.hasShaderF16 === false) {
    return preset.f32VariantId;
  }
  return presetId;
}

/** True for builds whose shaders use 16-bit floats (`q4f16_1`, `q0f16`, …): they need WebGPU `shader-f16`. */
function needsShaderF16(modelId: string): boolean {
  return /q\d+f16(?:_|-|$)/i.test(modelId);
}

/** Whether `preset` can run on a GPU whose `shader-f16` support is `hasShaderF16` (unknown counts as yes). */
function runsOnGpu(preset: WebLlmPreset, hasShaderF16: boolean | null | undefined): boolean {
  return hasShaderF16 !== false || !needsShaderF16(preset.id) || Boolean(preset.f32VariantId);
}

/** Device facts for `recommendPreset` (all optional; unknown values are ignored). */
export type WebLlmDeviceHints = {
  /** `WebGpuSupport.hasShaderF16`; `null` / `undefined` while unknown. */
  hasShaderF16?: boolean | null;
  /** `navigator.deviceMemory` in GB (browsers report a coarse 0.25 … 8). */
  deviceMemoryGB?: number;
  /** `matchMedia("(pointer: coarse)").matches`: a phone or tablet. */
  coarsePointer?: boolean;
};

/**
 * "Best for this device": Qwen 3.5 0.8B on touch devices or with ≤ 4 GB of memory, otherwise
 * Gemma 2 2B. Never a preset that cannot run when `hasShaderF16 === false` (a q4f16 build with no
 * FP32 variant is skipped). Returns a preset id (resolve the build to load with `presetAvailability`).
 */
export function recommendPreset(hints: WebLlmDeviceHints = {}): string {
  const memory = hints.deviceMemoryGB;
  const lowMemory = typeof memory === "number" && Number.isFinite(memory) && memory > 0 && memory <= 4;
  const constrained = hints.coarsePointer === true || lowMemory;
  const preferred = constrained
    ? [LIGHTEST_WEBLLM_MODEL, DEFAULT_WEBLLM_MODEL]
    : [DEFAULT_WEBLLM_MODEL, LIGHTEST_WEBLLM_MODEL];
  const lightestFirst = [...VISIBLE_WEBLLM_PRESETS].sort((a, b) => a.vramMB - b.vramMB).map((p) => p.id);
  for (const id of [...preferred, ...lightestFirst]) {
    const preset = WEBLLM_PRESETS.find((p) => p.id === id);
    if (preset && !preset.hidden && runsOnGpu(preset, hints.hasShaderF16)) return preset.id;
  }
  return LIGHTEST_WEBLLM_MODEL;
}

/** Whether a preset can be loaded on this GPU, and which build to load. */
export type PresetAvailability =
  | { ok: true; loadId: string }
  | {
      ok: false;
      /** "no-webgpu": no usable WebGPU; "no-f16": a q4f16 build with no FP32 variant on a GPU without `shader-f16`; "checking": the WebGPU probe has not finished. */
      reason: "no-webgpu" | "no-f16" | "checking";
    };

/**
 * Can `preset` run with this WebGPU `support` (`null` while the probe runs)? When it can,
 * `loadId` is the build to load (the FP32 variant on GPUs without `shader-f16`, the same id
 * `resolveLoadableModelId` returns). Disable the load button while `reason` is "checking".
 */
export function presetAvailability(
  preset: WebLlmPreset,
  support: WebGpuSupport | null | undefined,
): PresetAvailability {
  if (!support) return { ok: false, reason: "checking" };
  if (!support.supported) return { ok: false, reason: "no-webgpu" };
  if (support.hasShaderF16 === false && needsShaderF16(preset.id)) {
    return preset.f32VariantId ? { ok: true, loadId: preset.f32VariantId } : { ok: false, reason: "no-f16" };
  }
  return { ok: true, loadId: preset.id };
}

const WEBLLM_MODEL_CACHE = "webllm/model";

function prebuiltModelBaseUrl(modelId: string): string {
  return `https://huggingface.co/mlc-ai/${modelId}/resolve/main/`;
}

/** What `probeModelCache` found in Cache Storage for one model. */
export type CachedModelInfo = {
  /** Every weight shard listed in the model's tensor-cache.json is in Cache Storage. */
  cached: boolean;
  /** Bytes of all listed shards (only when `cached`). */
  bytes?: number;
  /**
   * Bytes of the shards already saved when only some are (an interrupted download; web-llm skips
   * saved shards on the next load, so it resumes).
   */
  partialBytes?: number;
  /** Bytes of all listed shards, whenever the model's tensor-cache.json is saved. */
  totalBytes?: number;
};

/** One opened cache, as far as `probeModelCache` reads it. */
type CacheLike = {
  keys(): Promise<ReadonlyArray<{ url: string }>>;
  match(url: string): Promise<{ json(): Promise<unknown> } | undefined>;
};

/** The subset of the Cache Storage API (`caches`) that `probeModelCache` reads; injectable for tests. */
export type CacheStorageLike = {
  keys(): Promise<string[]>;
  open(cacheName: string): Promise<CacheLike>;
};

/**
 * Lightweight cache probe that reads Cache Storage directly (same layout as WebLLM's
 * `hasModelInCache`: `tensor-cache.json` + every shard it lists) WITHOUT importing the multi-MB
 * WebLLM bundle. Reports complete downloads (`cached`, `bytes`) and partial ones (`partialBytes`
 * of `totalBytes`). Never throws: unavailable Cache Storage reports `{ cached: false }`.
 *
 * @param storage Cache Storage to read (defaults to the global `caches`).
 */
export async function probeModelCache(
  modelIds: readonly string[],
  storage?: CacheStorageLike | null,
): Promise<Record<string, CachedModelInfo>> {
  const out: Record<string, CachedModelInfo> = {};
  for (const id of modelIds) out[id] = { cached: false };
  try {
    const store: CacheStorageLike | null = storage ?? (typeof caches === "undefined" ? null : caches);
    if (!store) return out;
    const names = await store.keys();
    if (!names.includes(WEBLLM_MODEL_CACHE)) return out;
    const cache = await store.open(WEBLLM_MODEL_CACHE);
    const keys = new Set((await cache.keys()).map((r) => r.url));
    for (const id of modelIds) {
      try {
        out[id] = await probeOneModel(cache, keys, id);
      } catch {
        // A broken manifest for one model must not hide the others.
      }
    }
  } catch {
    // Cache Storage unavailable (private mode / insecure context) — report nothing cached.
  }
  return out;
}

async function probeOneModel(cache: CacheLike, keys: ReadonlySet<string>, modelId: string): Promise<CachedModelInfo> {
  const base = prebuiltModelBaseUrl(modelId);
  const jsonUrl = new URL("tensor-cache.json", base).href;
  if (!keys.has(jsonUrl)) return { cached: false };
  const res = await cache.match(jsonUrl);
  if (!res) return { cached: false };
  const json = (await res.json()) as { records?: unknown } | null;
  const records: unknown[] = Array.isArray(json?.records) ? json.records : [];
  if (records.length === 0) return { cached: false };

  let totalBytes = 0;
  let savedBytes = 0;
  let saved = 0;
  for (const record of records) {
    const { dataPath, nbytes } = (record ?? {}) as { dataPath?: unknown; nbytes?: unknown };
    const size = typeof nbytes === "number" && Number.isFinite(nbytes) && nbytes > 0 ? nbytes : 0;
    totalBytes += size;
    if (typeof dataPath === "string" && dataPath && keys.has(new URL(dataPath, base).href)) {
      saved += 1;
      savedBytes += size;
    }
  }
  const total = totalBytes > 0 ? { totalBytes } : {};
  if (saved === records.length) {
    return { cached: true, ...(totalBytes > 0 ? { bytes: totalBytes } : {}), ...total };
  }
  return { cached: false, ...(saved > 0 && savedBytes > 0 ? { partialBytes: savedBytes } : {}), ...total };
}

/** Remove a model's weights, wasm and config from the browser cache (uses WebLLM's own helper). */
export async function deleteModelFromCache(modelId: string): Promise<void> {
  const webllm = await import("@mlc-ai/web-llm");
  await webllm.deleteModelAllInfoInCache(modelId);
}

/** Phase of a WebLLM load, read from its progress text. */
export type WebLlmProgressPhase = "download" | "load-cache" | "init" | "other";

/** A WebLLM init-progress report parsed by `parseWebLlmProgressText`. */
export type ParsedWebLlmProgress = {
  phase: WebLlmProgressPhase;
  /** Megabytes fetched/loaded so far, when WebLLM reports it. */
  doneMB?: number;
  shardIndex?: number;
  shardTotal?: number;
  /** Short English label, e.g. "Downloading model · 512 MB" (fallback only: localized UIs translate `phase`). */
  label: string;
};

/** Parse WebLLM init-progress text ("Fetching param cache[12/38]: 512MB fetched. 34% completed …"). */
export function parseWebLlmProgressText(text: string | undefined): ParsedWebLlmProgress {
  const raw = (text ?? "").trim();
  const shard = raw.match(/\[(\d+)\s*\/\s*(\d+)\]/);
  const mb = raw.match(/(\d+(?:\.\d+)?)\s*MB\s*(?:fetched|loaded)/i);
  const doneMB = mb ? Number(mb[1]) : undefined;
  const shardIndex = shard ? Number(shard[1]) : undefined;
  const shardTotal = shard ? Number(shard[2]) : undefined;
  const withMb = (base: string) => (doneMB !== undefined ? `${base} · ${Math.round(doneMB).toLocaleString()} MB` : base);
  let phase: WebLlmProgressPhase = "other";
  let label = raw ? raw.split(/[.:]/)[0]!.trim() : "Preparing…";
  if (/fetching param cache|fetch(ing)? params|start to fetch/i.test(raw)) {
    phase = "download";
    label = withMb("Downloading model");
  } else if (/loading model from cache/i.test(raw)) {
    phase = "load-cache";
    label = withMb("Loading from cache");
  } else if (/shader|compil|finish loading|loading gpu|webgpu|initializ/i.test(raw)) {
    phase = "init";
    label = /finish loading/i.test(raw) ? "Ready" : "Preparing GPU";
  }
  return {
    phase,
    label,
    ...(doneMB !== undefined ? { doneMB } : {}),
    ...(shardIndex !== undefined ? { shardIndex } : {}),
    ...(shardTotal !== undefined ? { shardTotal } : {}),
  };
}

/** Result of `checkWebGpuSupport`. */
export type WebGpuSupport = {
  supported: boolean;
  /** Raw technical reason (English) when unsupported; the UI shows the translated "webgpu-unsupported" copy. */
  reason?: string;
  adapterName?: string;
  hasShaderF16?: boolean;
};

/** How long `checkWebGpuSupport` waits for `navigator.gpu.requestAdapter()` before giving up (ms). */
export const WEBGPU_ADAPTER_TIMEOUT_MS = 10_000;

/** `reason` of `checkWebGpuSupport` when `requestAdapter()` did not answer in time (raw English). */
export const WEBGPU_ADAPTER_TIMEOUT_REASON = "WebGPU adapter request timed out after 10 s";

/**
 * Checks whether WebGPU is available in the current environment (`navigator.gpu`).
 * Safe to call in Node/SSR where `navigator` is undefined. Always settles: a `requestAdapter()`
 * that has not answered after {@link WEBGPU_ADAPTER_TIMEOUT_MS} (some drivers never answer)
 * reports `{ supported: false, reason: WEBGPU_ADAPTER_TIMEOUT_REASON }`.
 */
export async function checkWebGpuSupport(): Promise<WebGpuSupport> {
  if (typeof navigator === "undefined" || !("gpu" in navigator) || !navigator.gpu) {
    return {
      supported: false,
      reason: "navigator.gpu is unavailable: this browser does not expose WebGPU, or it is turned off.",
    };
  }
  try {
    const gpu = navigator.gpu as {
      requestAdapter?: () => Promise<{
        info?: { description?: string; vendor?: string; architecture?: string };
        features?: Set<string>;
      } | null>;
    };
    if (typeof gpu.requestAdapter !== "function") {
      return { supported: true };
    }
    const timedOut: unique symbol = Symbol("timed-out");
    let timer: ReturnType<typeof setTimeout> | undefined;
    const timeout = new Promise<typeof timedOut>((resolve) => {
      timer = setTimeout(() => resolve(timedOut), WEBGPU_ADAPTER_TIMEOUT_MS);
    });
    let adapter: Awaited<ReturnType<NonNullable<typeof gpu.requestAdapter>>> | typeof timedOut;
    try {
      adapter = await Promise.race([gpu.requestAdapter(), timeout]);
    } finally {
      if (timer !== undefined) clearTimeout(timer);
    }
    if (adapter === timedOut) {
      return { supported: false, reason: WEBGPU_ADAPTER_TIMEOUT_REASON };
    }
    if (!adapter) {
      return {
        supported: false,
        reason: "No WebGPU graphics adapter was returned by the browser.",
      };
    }
    const info = adapter.info;
    const adapterName = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(" ").trim() || undefined;
    const hasShaderF16 = adapter.features?.has("shader-f16") ?? undefined;
    return {
      supported: true,
      ...(adapterName ? { adapterName } : {}),
      ...(hasShaderF16 !== undefined ? { hasShaderF16 } : {}),
    };
  } catch (err) {
    return {
      supported: false,
      reason: err instanceof Error ? err.message : "Failed to query WebGPU adapter.",
    };
  }
}

// ---------------------------------------------------------------------------
// Load errors: codes for the UI, raw text for a "Details" disclosure.
// ---------------------------------------------------------------------------

/** `ModelErrorKind` per load failure (matters only when `send()` triggers the load inside the harness). */
const LOAD_ERROR_KIND: Record<LoadErrorCode, ModelErrorKind> = {
  "webgpu-unsupported": "unreachable",
  "shader-f16-unsupported": "invalid",
  "out-of-memory": "server",
  // A lost device does not come back: loading or sending again in the same request fails again.
  "device-lost": "invalid",
  network: "unreachable",
  // Never raised here: the app tells it apart from "network" by the download progress.
  unreachable: "unreachable",
  "storage-full": "invalid",
  "worker-failed": "server",
  // The runtime's files are gone from the server: loading again in this page fails again.
  "app-updated": "invalid",
  unknown: "server",
};

/**
 * Patterns tried in order against an error's name, message and causes. Specific causes come
 * before generic ones: web-llm's DeviceLostError also mentions "out of memory", and its
 * shader-f16 error mentions "WebGPU". The app's own code failing to load is checked before all of
 * them (`loadErrorCodeOf`).
 */
const LOAD_ERROR_PATTERNS: ReadonlyArray<readonly [LoadErrorCode, RegExp]> = [
  ["shader-f16-unsupported", /shader[-_ ]?f16|ShaderF16|\bf16 (?:is )?not supported/i],
  ["device-lost", /DeviceLostError|device (?:was |is |has been )?lost|lost the (?:GPU|WebGPU) device/i],
  [
    "out-of-memory",
    /out of memory|\boom\b|allocation|failed to allocate|maxBufferSize|maxStorageBufferBindingSize|exceeds the max|insufficient (?:GPU |video )?memory|not enough (?:GPU |video )?memory/i,
  ],
  [
    "storage-full",
    /QuotaExceeded|quota|storage (?:is )?full|disk (?:is )?full|no space left|not enough (?:storage|disk space)|'put' on 'Cache'/i,
  ],
  [
    "network",
    /failed to fetch|fetch failed|network|load failed|net::ERR_|\bERR_[A-Z_]{3,}|ECONNRESET|ETIMEDOUT|ENOTFOUND|\bCORS\b|\b(?:403|404)\b/i,
  ],
  [
    "webgpu-unsupported",
    /WebGPUNotAvailableError|WebGPUNotFoundError|navigator\.gpu|WebGPU (?:is )?(?:not supported|unavailable|not available|disabled)|No WebGPU|compatible GPU|GPU adapter|requestAdapter/i,
  ],
  [
    "worker-failed",
    /worker failed|Web ?Worker is unavailable|Worker is not defined|Failed to construct 'Worker'|worker (?:script )?(?:error|crashed|terminated)/i,
  ],
];

const GENERIC_ERROR_NAMES = new Set(["Error", "ModelRequestError", "WebLlmLoadError"]);

/** Raw technical text of any thrown value: "Name: message" for named errors, else the message / string. */
function describeError(err: unknown): string {
  if (typeof err === "string") return err;
  if (err === null || err === undefined) return "";
  if (typeof err === "object") {
    const { name, message } = err as { name?: unknown; message?: unknown };
    const text = typeof message === "string" ? message : "";
    const label = typeof name === "string" && !GENERIC_ERROR_NAMES.has(name) && !text.startsWith(name) ? name : "";
    if (label && text) return `${label}: ${text}`;
    if (text || label) return text || label;
    try {
      return JSON.stringify(err) ?? "";
    } catch {
      return String(err);
    }
  }
  return String(err);
}

function loadErrorCodeOf(err: unknown): LoadErrorCode {
  // The app's own code failing to load comes first: its message holds a URL, which could contain
  // any of the words the patterns look for. After a deploy it would otherwise read as a network
  // failure ("Failed to fetch…"), whose advice (check the connection, try again) cannot help: only
  // a reload does. Offline, browsers word a chunk they could not fetch the same way, and then it
  // is a network failure.
  if (isChunkLoadError(err)) return isOffline() ? "network" : "app-updated";
  const parts: string[] = [];
  let current: unknown = err;
  for (let depth = 0; depth < 4 && current !== null && current !== undefined; depth++) {
    parts.push(describeError(current));
    current = typeof current === "object" ? (current as { cause?: unknown }).cause : undefined;
  }
  const text = parts.join(" | ");
  for (const [code, pattern] of LOAD_ERROR_PATTERNS) {
    if (pattern.test(text)) return code;
  }
  return "unknown";
}

/**
 * A failed `WebLlmAdapter.load()`. `code` says why (translate it in the UI); `message` is the raw
 * technical detail. Extends `ModelRequestError` so the harness handles it like any model error.
 */
export class WebLlmLoadError extends ModelRequestError {
  readonly code: LoadErrorCode;

  constructor(code: LoadErrorCode, message: string, options: { kind?: ModelErrorKind; cause?: unknown } = {}) {
    const kind = options.kind ?? LOAD_ERROR_KIND[code];
    super(message, kind === "unreachable" ? 0 : 500, {
      kind,
      ...(options.cause !== undefined ? { cause: options.cause } : {}),
    });
    this.name = "WebLlmLoadError";
    this.code = code;
  }
}

/** True for a cancelled operation (`DOMException` / `Error` named "AbortError"), e.g. a cancelled `load()`. */
export function isAbortError(err: unknown): boolean {
  return typeof err === "object" && err !== null && (err as { name?: unknown }).name === "AbortError";
}

/**
 * Map any model-load failure (a `WebLlmLoadError`, a web-llm error, a worker's error string, …)
 * to a `LoadErrorCode` the UI translates, with the raw message as `detail`. A cancelled load is
 * not an error: check `isAbortError(err)` first (an AbortError maps to "unknown" here).
 */
export function classifyLoadError(err: unknown): CodedError<LoadErrorCode> {
  const code = err instanceof WebLlmLoadError ? err.code : loadErrorCodeOf(err);
  const detail = describeError(err);
  return detail ? { code, detail } : { code };
}

function loadCancelledError(): DOMException {
  return new DOMException("Model loading was cancelled.", "AbortError");
}

function notLoadedError(): ModelRequestError {
  return new ModelRequestError("The WebLLM model is not loaded (it was unloaded). Call load() first.", 0, {
    kind: "invalid",
  });
}

function engineUnloadedError(): ModelRequestError {
  return new ModelRequestError("The WebLLM model was unloaded while this request was running.", 0, {
    kind: "invalid",
  });
}

// ---------------------------------------------------------------------------
// Exact speeds (WebLLM `usage.extra`).
// ---------------------------------------------------------------------------

/** Exact per-request speeds WebLLM reports in `usage.extra`. */
export type WebLlmRequestSpeed = {
  /** Prompt processing (prefill) speed, tokens/s. */
  prefillTps?: number;
  /** Generation (decode) speed, tokens/s. */
  decodeTps?: number;
  /** Time to first token (prefill time), ms. */
  ttftMs?: number;
  /** Whole request, ms. */
  e2eMs?: number;
};

/**
 * What WebLLM's `generateText` hands to `onUsage`: the usual token counts plus the raw provider
 * usage (with `extra`) for per-request speed logging. Read it with `readWebLlmSpeed`.
 */
export type WebLlmUsageReport = GenerateTextUsage;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Read WebLLM's exact speeds from a usage object: a raw `usage` (`{ extra }`), a
 * `ModelReply.providerUsage`, or a `WebLlmUsageReport` (`{ providerUsage: { extra } }`).
 * Non-finite and non-positive values are dropped; null when nothing usable is there.
 */
export function readWebLlmSpeed(usage: unknown): WebLlmRequestSpeed | null {
  if (!isRecord(usage)) return null;
  const extra = isRecord(usage.extra)
    ? usage.extra
    : isRecord(usage.providerUsage) && isRecord(usage.providerUsage.extra)
      ? usage.providerUsage.extra
      : null;
  if (!extra) return null;
  const positive = (value: unknown): number | undefined =>
    typeof value === "number" && Number.isFinite(value) && value > 0 ? value : undefined;
  const prefillTps = positive(extra.prefill_tokens_per_s);
  const decodeTps = positive(extra.decode_tokens_per_s);
  const ttftS = positive(extra.time_to_first_token_s);
  const e2eS = positive(extra.e2e_latency_s);
  const speed: WebLlmRequestSpeed = {
    ...(prefillTps !== undefined ? { prefillTps } : {}),
    ...(decodeTps !== undefined ? { decodeTps } : {}),
    ...(ttftS !== undefined ? { ttftMs: ttftS * 1000 } : {}),
    ...(e2eS !== undefined ? { e2eMs: e2eS * 1000 } : {}),
  };
  return Object.keys(speed).length > 0 ? speed : null;
}

/** Copy of a provider usage object (its `extra` copied too) so callers never hold engine internals. */
function copyProviderUsage(raw: Record<string, unknown>): Record<string, unknown> {
  return isRecord(raw.extra) ? { ...raw, extra: { ...raw.extra } } : { ...raw };
}

// ---------------------------------------------------------------------------
// Engine, runtime and adapter types.
// ---------------------------------------------------------------------------

/** web-llm's init-progress report (`InitProgressReport`). */
export type WebLlmInitProgress = {
  progress: number;
  timeElapsed: number;
  text: string;
};

/** The parts of a web-llm `MLCEngine` the adapter uses. */
export type WebLlmEngineLike = {
  chat: {
    completions: {
      create(request: Record<string, unknown>): Promise<unknown>;
    };
  };
  unload?(): Promise<void>;
  interruptGenerate?(): void | Promise<void>;
};

/** The web-llm engine config the adapter passes through. */
export type WebLlmEngineConfig = {
  initProgressCallback?: (report: WebLlmInitProgress) => void;
};

/** The parts of `@mlc-ai/web-llm` the adapter uses; injectable so the lifecycle can be tested without a GPU. */
export type WebLlmRuntime = {
  /** `CreateWebWorkerMLCEngine`: settles only when the worker replies (never, once it is terminated). */
  createWorkerEngine(
    worker: Worker,
    modelId: string,
    engineConfig: WebLlmEngineConfig,
    chatOpts: Record<string, unknown>,
  ): Promise<WebLlmEngineLike>;
  /** `CreateMLCEngine` on the main thread (only with `useWorker: false`). */
  createEngine(
    modelId: string,
    engineConfig: WebLlmEngineConfig,
    chatOpts: Record<string, unknown>,
  ): Promise<WebLlmEngineLike>;
  /** `conv_config` overrides of the prebuilt catalog record for `modelId`, if any. */
  convConfigOverrides?(modelId: string): Record<string, unknown> | undefined;
  /** Model ids with native OpenAI-style function calling. */
  functionCallingModelIds?: readonly string[];
};

/**
 * The default `loadRuntime`: a dynamic `import("@mlc-ai/web-llm")`. Exported so that an app can
 * wrap it (`loadRuntime: () => watch(importWebLlmRuntime)`) to learn of a failed load.
 */
export async function importWebLlmRuntime(): Promise<WebLlmRuntime> {
  const webllm = await import("@mlc-ai/web-llm");
  return {
    createWorkerEngine: async (worker, modelId, engineConfig, chatOpts) =>
      (await webllm.CreateWebWorkerMLCEngine(worker, modelId, engineConfig, chatOpts)) as unknown as WebLlmEngineLike,
    createEngine: async (modelId, engineConfig, chatOpts) =>
      (await webllm.CreateMLCEngine(modelId, engineConfig, chatOpts)) as unknown as WebLlmEngineLike,
    convConfigOverrides: (modelId) => {
      const record = webllm.prebuiltAppConfig?.model_list?.find(
        (m: { model_id?: string }) => m.model_id === modelId,
      ) as { overrides?: { conv_config?: Record<string, unknown> } } | undefined;
      return record?.overrides?.conv_config;
    },
    functionCallingModelIds: webllm.functionCallingModelIds ?? [],
  };
}

/** Default time `unload()` waits for the engine to free GPU memory before terminating the worker. */
const DEFAULT_UNLOAD_TIMEOUT_MS = 2000;

/** Options for `createWebLlmAdapter`. */
export type WebLlmAdapterOptions = {
  modelId?: string;
  contextTokens?: number;
  /** Defaults to true. Refuses to block main thread when Web Worker fails unless explicitly false. */
  useWorker?: boolean;
  createWorker?: () => Worker;
  initProgressCallback?: (report: WebLlmInitProgress) => void;
  temperature?: number;
  /** The most tokens a reply may have, for requests that do not say. It is also the adapter's
   *  `capabilities.outputTokens`, so the harness never asks for more. */
  maxOutputTokens?: number;
  repetitionPenalty?: number;
  /** Enable `<think>` reasoning output on thinking-capable models (`Qwen3`, `Qwen3.5`, `SmolLM3`). Defaults to true.
   *  On those models, a request with `thinking: "off"` turns it off for that request (`enable_thinking: false`). */
  enableThinking?: boolean;
  /** Optional pre-built or mock engine for testing (the adapter starts out loaded). */
  engine?: WebLlmEngineLike;
  /** Optional list of model IDs supporting native OpenAI `tools` parameter. */
  nativeFunctionCallingModels?: readonly string[];
  /** WebGPU probe run before loading (default `checkWebGpuSupport`). Injectable for tests. */
  checkWebGpu?: () => Promise<WebGpuSupport>;
  /** Supplies the web-llm runtime (default: dynamic `import("@mlc-ai/web-llm")`). Injectable for tests. */
  loadRuntime?: () => Promise<WebLlmRuntime>;
  /** How long `unload()` waits for the engine to free GPU memory before terminating the worker. Default 2000 ms. */
  unloadTimeoutMs?: number;
};

/** A WebLLM `ModelAdapter` with an explicit, cancellable load / unload lifecycle. */
export interface WebLlmAdapter extends ModelAdapter {
  /**
   * Download (if needed) and initialise the model. Concurrent calls share one load. Aborting any
   * caller's `signal` (or calling `unload()`) cancels it: the promise rejects with a `DOMException`
   * named "AbortError", the worker is terminated and a later `load()` starts fresh. An already
   * aborted `signal` rejects at once. Other failures reject with a `WebLlmLoadError`
   * (`classifyLoadError` gives the code).
   */
  load(signal?: AbortSignal): Promise<void>;
  /**
   * Cancel any load, stop a running generation, free the engine (waiting at most
   * `unloadTimeoutMs`) and terminate the worker. Always settles. Requests still running reject;
   * `send()` then fails fast until `load()` is called again.
   */
  unload(): Promise<void>;
  isLoaded(): boolean;
  getModelId(): string;
  setEnableThinking(enabled: boolean): void;
}

type WebLlmMessage = {
  role: "system" | "user" | "assistant" | "tool";
  content: string | null;
  tool_calls?: Array<{
    id: string;
    type: "function";
    function: { name: string; arguments: string };
  }>;
  tool_call_id?: string;
};

type StreamChunk = {
  choices?: Array<{
    delta?: {
      content?: string | null;
      reasoning_content?: string | null;
      reasoning?: string | null;
      thinking?: string | null;
      tool_calls?: Array<{
        id?: string;
        function?: { name?: string; arguments?: string };
      }>;
    };
    finish_reason?: string | null;
  }>;
  usage?: unknown;
};

type Completion = {
  choices?: Array<{
    message?: {
      content?: string | null;
      reasoning_content?: string | null;
      reasoning?: string | null;
      thinking?: string | null;
      tool_calls?: Array<{
        id?: string;
        function?: { name?: string; arguments?: string };
      }>;
    };
    finish_reason?: string | null;
  }>;
  usage?: unknown;
};

function compactToolBlock(tools: readonly ToolDeclaration[]): string {
  const specs = tools.map((t) => {
    const props = t.parameters.properties ?? {};
    const required = new Set(t.parameters.required ?? []);
    const fields = Object.entries(props)
      .map(([k, v]) => `${k} (${v.type}${v.enum ? `:${v.enum.join("|")}` : ""}${required.has(k) ? ", required" : ""})`)
      .join(", ");
    return `- ${t.name}(${fields}): ${t.description}`;
  });
  const exampleName = tools[0]?.name ?? "search_document";
  return [
    "Available tools:",
    ...specs,
    `Only call a tool when needed, using valid JSON: <tool_call>{"name": "${exampleName}", "arguments": {...}}</tool_call>`,
    "You may emit multiple <tool_call> blocks if needed, otherwise answer directly in plain text.",
  ].join("\n");
}

/** The line added after the last user message of an answer request (toolChoice "none"). */
const ANSWER_NOTE = "Do not call any tools. Write your final grounded answer now with (filename Lnnn) citations.";

/** A tool call as `send` writes it for a model without native tools. */
function toolCallLine(call: ToolCall): string {
  return `<tool_call>${JSON.stringify({ name: call.name, arguments: call.args ?? {} })}</tool_call>`;
}

/** A call's result as `send` writes it for a model without native tools. */
function toolResponseBlock(call: ToolCall, result: unknown): string {
  return `<tool_response name="${call.name}">\n${JSON.stringify(result)}\n</tool_response>`;
}

/**
 * The conversation an engine holds after a chat request that ended well: the messages sent (as JSON),
 * the text the model wrote as WebLLM keeps it (every streamed piece, think tags and all), and the
 * request's whole count with the reply's.
 */
type HeldChat = { engine: WebLlmEngineLike; messages: string[]; output: string; tokens: number };

/**
 * Whether WebLLM goes on from `held` for `messages`, as its compareConversationObject finds: the same
 * messages, then the reply as the model wrote it, then one more. It then reads only that last message
 * (and the reply's end), and its `usage.prompt_tokens` counts only that.
 */
function continuesHeldChat(held: HeldChat, messages: readonly WebLlmMessage[]): boolean {
  const n = held.messages.length;
  if (messages.length !== n + 2) return false;
  for (let i = 0; i < n; i++) {
    if (JSON.stringify(messages[i]) !== held.messages[i]) return false;
  }
  const reply = messages[n]!;
  return reply.role === "assistant" && !reply.tool_calls && reply.content === held.output;
}

/** A reply's usage, with the part of the request WebLLM did not read again added back: the whole
 *  request's count, as other servers report it, and that part as cached. */
function wholeUsage(usage: Partial<ModelUsage> | undefined, reusedTokens: number): Partial<ModelUsage> | undefined {
  if (!usage || usage.inputTokens === undefined || reusedTokens <= 0) return usage;
  return { ...usage, inputTokens: usage.inputTokens + reusedTokens, cachedInputTokens: reusedTokens };
}

function buildMessages(
  request: ModelRequest,
  useNativeTools: boolean,
): WebLlmMessage[] {
  const out: WebLlmMessage[] = [];
  const hasTools = Boolean(request.tools && request.tools.length > 0 && request.toolChoice !== "none");
  const systemText =
    !useNativeTools && hasTools && request.tools
      ? [request.system, compactToolBlock(request.tools)].filter(Boolean).join("\n\n")
      : request.system;

  if (systemText) {
    out.push({ role: "system", content: systemText });
  }

  let roundNum = 0;
  for (const msg of request.messages) {
    if (msg.role !== "tools") {
      const text = msg.parts.map((p) => p.text).filter(Boolean).join("\n\n").trim();
      if (!text) continue;
      const last = out[out.length - 1];
      if (last && last.role === msg.role && !last.tool_calls) {
        last.content = [last.content ?? "", text].filter(Boolean).join("\n\n");
      } else {
        out.push({ role: msg.role, content: text });
      }
      continue;
    }

    roundNum += 1;
    if (useNativeTools) {
      out.push({
        role: "assistant",
        content: null,
        tool_calls: msg.calls.map((c, idx) => ({
          id: c.id ?? `wcall_${roundNum}_${idx + 1}`,
          type: "function",
          function: { name: c.name, arguments: JSON.stringify(c.args ?? {}) },
        })),
      });
      for (let idx = 0; idx < msg.answers.length; idx++) {
        const ans = msg.answers[idx]!;
        out.push({
          role: "tool",
          tool_call_id: ans.call.id ?? `wcall_${roundNum}_${idx + 1}`,
          content: JSON.stringify(ans.result),
        });
      }
    } else {
      const callText = msg.calls.map(toolCallLine).join("\n");
      out.push({ role: "assistant", content: callText });

      const resultText = msg.answers.map((a) => toolResponseBlock(a.call, a.result)).join("\n");
      const last = out[out.length - 1];
      if (last && last.role === "user") {
        last.content = [last.content ?? "", resultText].filter(Boolean).join("\n\n");
      } else {
        out.push({ role: "user", content: resultText });
      }
    }
  }

  if (request.toolChoice === "none") {
    const last = out[out.length - 1];
    if (last && last.role === "user") {
      last.content = [last.content ?? "", ANSWER_NOTE].filter(Boolean).join("\n\n");
    } else {
      out.push({ role: "user", content: ANSWER_NOTE });
    }
  }

  return out;
}

/**
 * Wording of a lost WebGPU device: web-llm's DeviceLostError ("The WebGPU device was lost …"), the
 * browser's "Device lost" / "instance dropped" messages and driver codes. Kept in step with the
 * "gpu-lost" wording of `chatErrorFromUnknown` in the Studio (tiny-harness-studio,
 * src/state/run.ts), so every reply that ends as "gpu-lost" was also never retried.
 */
const DEVICE_LOST_WORDING =
  /\bdevice\s+(?:was\s+|is\s+|has\s+been\s+|got\s+)?lost\b|\bdevicelost|\blost\s+the\s+(?:Web)?GPU\s+device\b|\bdevice[\s_-]*(?:removed|hung|reset)\b|\bVK_ERROR_DEVICE_LOST\b|\bDXGI_ERROR_DEVICE_(?:REMOVED|HUNG|RESET)\b|\bGPU\s+(?:device\s+|connection\s+|process\s+)?(?:was\s+|has\s+been\s+)?(?:lost|crashed)\b|\binstance\s+(?:dropped|reference\s+no\s+longer\s+exists)\b/i;

/**
 * True when `err` (or one of its causes, up to 4 deep) says the WebGPU device was lost: an error
 * named like web-llm's `DeviceLostError`, or device-lost wording in a message. The engine on that
 * device is gone: every later request on it fails the same way.
 */
export function isWebGpuDeviceLost(err: unknown): boolean {
  let current: unknown = err;
  for (let depth = 0; depth < 4 && current !== null && current !== undefined; depth++) {
    if (typeof current === "string") return DEVICE_LOST_WORDING.test(current);
    if (typeof current !== "object") return false;
    const { name, message, cause } = current as { name?: unknown; message?: unknown; cause?: unknown };
    if (typeof name === "string" && /devicelost/i.test(name)) return true;
    if (typeof message === "string" && DEVICE_LOST_WORDING.test(message)) return true;
    current = cause;
  }
  return false;
}

/**
 * A message for a lost device that says so on its own: the first message in `err`'s cause chain
 * with device-lost wording, else `err`'s message prefixed with "WebGPU device lost: ". A harness
 * "error" event after a tool round carries only the message and kind, and the reply must still
 * report "gpu-lost" from it.
 */
function deviceLostMessage(err: unknown): string {
  let current: unknown = err;
  for (let depth = 0; depth < 4 && current !== null && current !== undefined; depth++) {
    const message =
      typeof current === "string"
        ? current
        : typeof current === "object" && typeof (current as { message?: unknown }).message === "string"
          ? (current as { message: string }).message
          : "";
    if (DEVICE_LOST_WORDING.test(message)) return message;
    current = typeof current === "object" ? (current as { cause?: unknown }).cause : undefined;
  }
  const outer = err instanceof Error ? err.message : typeof err === "string" ? err : "";
  return outer ? `WebGPU device lost: ${outer}` : "WebGPU device lost";
}

function classifyWebLlmError(err: unknown): ModelRequestError {
  // Checked first: web-llm's DeviceLostError also mentions "context length" and "out of memory".
  // Not retryable (kind "invalid"), so withRetry never re-sends to the dead engine; the cause is
  // kept and the message names the lost device, so the reply still reports "gpu-lost".
  if (isWebGpuDeviceLost(err)) {
    const lostMessage = deviceLostMessage(err);
    if (err instanceof ModelRequestError && err.kind === "invalid" && err.message === lostMessage) return err;
    return new ModelRequestError(lostMessage, 500, { kind: "invalid", cause: err });
  }
  if (err instanceof ModelRequestError) return err;
  const message = err instanceof Error ? err.message : String(err);
  if (/context|window|exceed|too long|kv cache|token limit/i.test(message)) {
    return new ModelRequestError(message, 400, { kind: "context_overflow", cause: err });
  }
  if (/webgpu|adapter|navigator\.gpu|oom|out of memory|worker/i.test(message)) {
    return new ModelRequestError(message, 500, { kind: "server", cause: err });
  }
  return new ModelRequestError(message, 500, { kind: "invalid", cause: err });
}

function extractUsage(raw: unknown): Partial<ModelUsage> | undefined {
  if (!raw || typeof raw !== "object") return undefined;
  const u = raw as Record<string, unknown>;
  const inputTokens = typeof u.prompt_tokens === "number" ? u.prompt_tokens : undefined;
  const outputTokens = typeof u.completion_tokens === "number" ? u.completion_tokens : undefined;
  if (inputTokens === undefined && outputTokens === undefined) return undefined;
  return {
    ...(inputTokens !== undefined ? { inputTokens } : {}),
    ...(outputTokens !== undefined ? { outputTokens } : {}),
  };
}

// ---------------------------------------------------------------------------
// Promise helpers for the cancellable lifecycle.
// ---------------------------------------------------------------------------

/** Runs `fn`, turning a synchronous throw (or a non-promise return) into a promise. */
function invoke<T>(fn: () => Promise<T>): Promise<T> {
  try {
    return Promise.resolve(fn());
  } catch (err) {
    return Promise.reject(err);
  }
}

/** Calls `fn` and ignores any error it throws or rejects with. */
function quietly(fn: () => unknown): void {
  try {
    const result = fn();
    if (result && typeof (result as PromiseLike<unknown>).then === "function") {
      (result as PromiseLike<unknown>).then(undefined, () => undefined);
    }
  } catch {
    // ignore
  }
}

/** Settles like `promise`, or rejects with `makeError()` as soon as `signal` aborts. */
function raceAbort<T>(promise: Promise<T>, signal: AbortSignal, makeError: () => unknown): Promise<T> {
  if (signal.aborted) {
    promise.catch(() => undefined);
    return Promise.reject(makeError());
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(makeError());
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (err: unknown) => {
        signal.removeEventListener("abort", onAbort);
        reject(err);
      },
    );
  });
}

/** `source`, with every `next()` raced against `signal` so a dead engine cannot hang the consumer. */
function raceIterable<T>(source: AsyncIterable<T>, signal: AbortSignal, makeError: () => unknown): AsyncIterable<T> {
  return {
    [Symbol.asyncIterator](): AsyncIterator<T> {
      const inner = source[Symbol.asyncIterator]();
      return {
        next: () => raceAbort(invoke(() => inner.next()), signal, makeError),
        return: async (value?: unknown): Promise<IteratorResult<T>> => {
          const close = inner.return;
          if (!close) return { done: true, value: undefined };
          if (signal.aborted) {
            // The engine is gone: never wait on a generator that may not resume.
            void invoke(() => close.call(inner, value)).catch(() => undefined);
            return { done: true, value: undefined };
          }
          return close.call(inner, value);
        },
      };
    },
  };
}

/** Resolves once `promise` settles or `ms` pass, whichever comes first. Never rejects. */
function settleWithin(promise: Promise<unknown>, ms: number): Promise<void> {
  return new Promise<void>((resolve) => {
    const timer = setTimeout(resolve, ms);
    const done = () => {
      clearTimeout(timer);
      resolve();
    };
    promise.then(done, done);
  });
}

function releaseEngine(engine: WebLlmEngineLike): void {
  quietly(() => engine.unload?.());
}

type PendingLoad = { controller: AbortController; promise: Promise<WebLlmEngineLike> };

/**
 * Creates a browser-native WebGPU model adapter powered by `@mlc-ai/web-llm`.
 * Runs inside a dedicated Web Worker (`webllm-worker.ts`) so WebGPU never freezes the UI thread.
 */
export function createWebLlmAdapter(options: WebLlmAdapterOptions = {}): WebLlmAdapter {
  const modelId = options.modelId ?? DEFAULT_WEBLLM_MODEL;
  const preset = getWebLlmPreset(modelId);
  const safeMaxContext = preset?.contextTokens ?? 4096;
  const contextTokens = Math.max(
    1024,
    Math.min(options.contextTokens ?? safeMaxContext, safeMaxContext),
  );
  const isQwen35 = /^qwen3\.5/i.test(modelId);
  const isThinkingModel = isThinkingModelId(modelId);
  let enableThinking = options.enableThinking ?? true;
  const checkWebGpu = options.checkWebGpu ?? checkWebGpuSupport;
  const loadRuntime = options.loadRuntime ?? importWebLlmRuntime;
  const unloadTimeoutMs = Math.max(0, options.unloadTimeoutMs ?? DEFAULT_UNLOAD_TIMEOUT_MS);

  const samplingFor = (isThinking: boolean, maxOut?: number) => {
    if (isQwen35) {
      return {
        temperature: options.temperature ?? (isThinking ? 0.7 : 0.6),
        top_p: 0.95,
        repetition_penalty: options.repetitionPenalty ?? 1.0,
        presence_penalty: 1.2,
        max_tokens: maxOut ?? options.maxOutputTokens ?? (isThinking ? 1536 : 768),
      };
    }
    if (isThinkingModel) {
      return {
        temperature: options.temperature ?? (isThinking ? 0.6 : 0.3),
        top_p: 0.95,
        repetition_penalty: options.repetitionPenalty ?? 1.05,
        max_tokens: maxOut ?? options.maxOutputTokens ?? (isThinking ? 1536 : 768),
      };
    }
    return {
      temperature: options.temperature ?? 0.2,
      repetition_penalty: options.repetitionPenalty ?? 1.08,
      max_tokens: maxOut ?? options.maxOutputTokens ?? 768,
    };
  };

  let engine: WebLlmEngineLike | null = options.engine ?? null;
  let worker: Worker | null = null;
  /** The load in flight (shared by concurrent callers). */
  let pending: PendingLoad | null = null;
  /** The unload in flight: a new load waits for it so two engines never share VRAM. */
  let unloading: Promise<void> | null = null;
  /** Set by unload(): requests then fail fast instead of silently loading the model again. */
  let unloaded = false;
  /** Aborted by unload() so in-flight requests settle instead of waiting on a dead worker. */
  let session = new AbortController();
  let nativeFcIds: readonly string[] = options.nativeFunctionCallingModels ?? [];
  /** What the engine holds after the last chat request, when it ended well (`HeldChat`). */
  let heldChat: HeldChat | null = null;

  const capabilities: ModelCapabilities = {
    contextTokens,
    supportsTools: true,
    supportsStreaming: true,
    // No tokenScale. The harness's estimate is checked against the tokenizers of Qwen 3.5, Qwen 2.5
    // (which Qwen 3 and Qwen 2.5 Coder share), Gemma 3 and Gemma 2 (test/fixtures/token-counts.json),
    // not against Llama 3's (Llama 3.2, Hermes 3) or Gemma 4's. The loop learns the rest from each
    // reply's count of its request, which `send` reports whole.
    // The harness sizes every request's output itself, and never asks for more than this.
    ...(options.maxOutputTokens ? { outputTokens: options.maxOutputTokens } : {}),
    // A request's `thinking: "off"` is sent as `enable_thinking: false`, and only to the models
    // `isThinkingModelId` names: only they are switched off.
    switchesThinkingOff: isThinkingModel,
    // What `send` adds for tools: the short list after a blank line at the end of the system text
    // (none for an answer), or the declarations as the `tools` field for a model with native tools;
    // and for an answer (toolChoice "none") the note after a blank line at the end of the last user
    // message.
    toolListText: (tools, toolChoice) => {
      if (tools.length === 0) return "";
      const list = supportsNativeTools()
        ? JSON.stringify(tools.map((t) => ({ type: "function", function: t })))
        : toolChoice === "none"
          ? ""
          : `\n\n${compactToolBlock(tools)}`;
      return toolChoice === "none" ? `${list}\n\n${ANSWER_NOTE}` : list;
    },
    // What `send` writes for a tool round: the tagged lines, or for a model with native tools the
    // call's name and arguments, and the result, as JSON in their fields.
    toolCallText: (call) =>
      supportsNativeTools() ? JSON.stringify({ name: call.name, arguments: call.args ?? {} }) : toolCallLine(call),
    toolResultText: (call, result) => (supportsNativeTools() ? JSON.stringify(result) : toolResponseBlock(call, result)),
  };

  function asLoadError(err: unknown): WebLlmLoadError {
    if (err instanceof WebLlmLoadError) return err;
    return new WebLlmLoadError(loadErrorCodeOf(err), `Loading ${modelId} failed: ${describeError(err)}`, {
      cause: err,
    });
  }

  function spawnWorker(): Worker {
    if (!options.createWorker && typeof Worker === "undefined") {
      throw new WebLlmLoadError(
        "worker-failed",
        "Web Worker is unavailable in this environment; refusing to run WebGPU on the main thread.",
        { kind: "unreachable" },
      );
    }
    try {
      return options.createWorker
        ? options.createWorker()
        : new Worker(new URL("./webllm-worker.js", import.meta.url), { type: "module" });
    } catch (err) {
      throw new WebLlmLoadError("worker-failed", `WebGPU worker failed to initialize ${modelId}: ${describeError(err)}`, {
        cause: err,
      });
    }
  }

  /** Rejects when the worker reports a script error (e.g. its module failed to load) during creation. */
  function watchWorkerCrash(spawned: Worker): { crashed: Promise<never>; dispose: () => void } {
    let onError: ((event: Event) => void) | undefined;
    const crashed = new Promise<never>((_, reject) => {
      onError = (event: Event) => {
        const message = (event as { message?: unknown }).message;
        reject(
          new WebLlmLoadError(
            "worker-failed",
            `WebGPU worker failed to initialize ${modelId}: ${typeof message === "string" && message ? message : "the worker script failed to run"}`,
          ),
        );
      };
      spawned.addEventListener?.("error", onError);
    });
    crashed.catch(() => undefined);
    return {
      crashed,
      dispose: () => {
        if (onError) spawned.removeEventListener?.("error", onError);
      },
    };
  }

  function chatOptionsFor(runtime: WebLlmRuntime): Record<string, unknown> {
    const chatOpts: Record<string, unknown> = { context_window_size: contextTokens };
    if (isQwen35) {
      chatOpts.conv_config = {
        ...(runtime.convConfigOverrides?.(modelId) ?? { stop_token_ids: [248046, 248044] }),
        role_empty_sep: "\n<think>\n",
      };
    }
    return chatOpts;
  }

  /** One load attempt. Every await is raced against `signal`; on success it commits `engine` / `worker`. */
  async function runLoad(signal: AbortSignal): Promise<WebLlmEngineLike> {
    const step = <T>(work: Promise<T>): Promise<T> => raceAbort(work, signal, loadCancelledError);

    if (unloading) await step(unloading);
    const support = await step(invoke(checkWebGpu));
    if (!support.supported) {
      throw new WebLlmLoadError("webgpu-unsupported", support.reason ?? "WebGPU is not supported in this browser.");
    }
    const runtime = await step(invoke(loadRuntime));
    nativeFcIds = options.nativeFunctionCallingModels ?? runtime.functionCallingModelIds ?? [];
    const chatOpts = chatOptionsFor(runtime);
    const engineConfig: WebLlmEngineConfig = {
      initProgressCallback: (report) => {
        if (!signal.aborted) options.initProgressCallback?.(report);
      },
    };
    if (signal.aborted) throw loadCancelledError();

    if (options.useWorker === false) {
      const creating = invoke(() => runtime.createEngine(modelId, engineConfig, chatOpts));
      let created: WebLlmEngineLike;
      try {
        created = await step(creating);
      } catch (err) {
        if (isAbortError(err)) {
          // A main-thread load cannot be interrupted: free the engine if it still finishes.
          creating.then(releaseEngine, () => undefined);
          throw err;
        }
        throw asLoadError(err);
      }
      if (signal.aborted) {
        releaseEngine(created);
        throw loadCancelledError();
      }
      engine = created;
      return created;
    }

    const spawned = spawnWorker();
    const watch = watchWorkerCrash(spawned);
    try {
      const created = await step(
        Promise.race([
          invoke(() => runtime.createWorkerEngine(spawned, modelId, engineConfig, chatOpts)),
          watch.crashed,
        ]),
      );
      if (signal.aborted) throw loadCancelledError();
      worker = spawned;
      engine = created;
      return created;
    } catch (err) {
      // web-llm's worker calls only settle when the worker replies: terminating it is the only way out.
      spawned.terminate();
      throw isAbortError(err) ? err : asLoadError(err);
    } finally {
      watch.dispose();
    }
  }

  function startLoad(): PendingLoad {
    const controller = new AbortController();
    const promise = runLoad(controller.signal).finally(() => {
      if (pending?.controller === controller) pending = null;
    });
    promise.catch(() => undefined);
    const record: PendingLoad = { controller, promise };
    pending = record;
    return record;
  }

  function ensureLoaded(): Promise<WebLlmEngineLike> {
    if (engine) return Promise.resolve(engine);
    return (pending ?? startLoad()).promise;
  }

  /** The engine for a request: loads on first use, but never silently after an explicit unload(). */
  function ensureReady(): Promise<WebLlmEngineLike> {
    if (engine) return Promise.resolve(engine);
    if (unloaded) return Promise.reject(notLoadedError());
    return ensureLoaded();
  }

  /**
   * The engine for a request that began in session `live`. Rejects with "unloaded" instead of
   * handing out an engine that unload() has already released (or a load it cancelled).
   */
  async function engineFor(live: AbortSignal): Promise<WebLlmEngineLike> {
    try {
      const active = await raceAbort(ensureReady(), live, engineUnloadedError);
      if (live.aborted) throw engineUnloadedError();
      return active;
    } catch (err) {
      throw live.aborted ? engineUnloadedError() : err;
    }
  }

  async function load(signal?: AbortSignal): Promise<void> {
    if (signal?.aborted) {
      pending?.controller.abort();
      throw loadCancelledError();
    }
    unloaded = false;
    if (engine) return;
    const current = pending ?? startLoad();
    if (!signal) {
      await current.promise;
      return;
    }
    const onAbort = () => current.controller.abort();
    signal.addEventListener("abort", onAbort, { once: true });
    try {
      await current.promise;
    } finally {
      signal.removeEventListener("abort", onAbort);
    }
  }

  function unload(): Promise<void> {
    unloaded = true;
    const attempt = pending;
    pending = null;
    attempt?.controller.abort();
    session.abort();
    session = new AbortController();
    const active = engine;
    const activeWorker = worker;
    engine = null;
    worker = null;

    const run = (async () => {
      if (active) {
        quietly(() => active.interruptGenerate?.());
        if (active.unload) await settleWithin(invoke(() => active.unload!()), unloadTimeoutMs);
      }
      try {
        activeWorker?.terminate();
      } catch {
        // ignore
      }
    })();
    const tracked: Promise<void> = run.finally(() => {
      if (unloading === tracked) unloading = null;
    });
    unloading = tracked;
    return tracked;
  }

  function supportsNativeTools(): boolean {
    return nativeFcIds.includes(modelId);
  }

  const generateText: GenerateText = async ({ system, prompt, maxOutputTokens, signal, onTruncated, onUsage }) => {
    const live = session.signal;
    const active = await engineFor(live);
    // Its own conversation takes the engine's place.
    heldChat = null;
    const onAbort = () => {
      quietly(() => active.interruptGenerate?.());
    };
    signal?.addEventListener("abort", onAbort, { once: true });
    try {
      const sampling = samplingFor(false, Math.min(maxOutputTokens, 768));
      const completion = (await raceAbort(
        invoke(() =>
          active.chat.completions.create({
            messages: [
              ...(system ? [{ role: "system", content: system }] : []),
              { role: "user", content: prompt },
            ],
            ...sampling,
            ...(isThinkingModel ? { extra_body: { enable_thinking: false } } : {}),
            stream: false,
          }),
        ),
        live,
        engineUnloadedError,
      )) as Completion;
      const first = completion.choices?.[0];
      if (first?.finish_reason === "length") onTruncated?.();
      const usage = extractUsage(completion.usage);
      if (usage) {
        const report: WebLlmUsageReport = isRecord(completion.usage)
          ? { ...usage, providerUsage: copyProviderUsage(completion.usage) }
          : usage;
        onUsage?.(report);
      }
      return stripThinkTags(first?.message?.content ?? "");
    } catch (err) {
      if (signal?.aborted) throw err;
      throw classifyWebLlmError(err);
    } finally {
      signal?.removeEventListener("abort", onAbort);
    }
  };

  return {
    id: modelId,
    name: preset?.label ?? modelId,
    capabilities,
    generateText,
    load,
    unload,
    isLoaded: () => engine !== null,
    getModelId: () => modelId,
    setEnableThinking: (enabled: boolean) => {
      enableThinking = enabled;
    },

    async send(request: ModelRequest, hooks: SendHooks = {}): Promise<ModelReply> {
      if (hooks.signal?.aborted) {
        throw hooks.signal.reason ?? new DOMException("Aborted", "AbortError");
      }

      const live = session.signal;
      const active = await engineFor(live);
      const useNative = supportsNativeTools() && Boolean(request.tools?.length);
      const messages = buildMessages(request, useNative);
      // What WebLLM does not read again, when this request goes on from the conversation it holds.
      const reusedTokens =
        heldChat && heldChat.engine === active && continuesHeldChat(heldChat, messages) ? heldChat.tokens : 0;
      heldChat = null;
      const declaredNames = new Set((request.tools ?? []).map((t) => t.name));
      // Thinking for this request: on for the adapter, and not switched off by the request. Only a
      // model that gets `enable_thinking` is switched off: any other thinks as it would, and its
      // thinking is reported.
      const thinkingOn = enableThinking && (request.thinking !== "off" || !isThinkingModel);

      const sampling = samplingFor(thinkingOn, request.maxOutputTokens);
      const reqBody: Record<string, unknown> = {
        messages,
        ...sampling,
        ...(request.temperature !== undefined ? { temperature: request.temperature } : {}),
        ...(isThinkingModel ? { extra_body: { enable_thinking: thinkingOn } } : {}),
        ...(useNative && request.tools?.length
          ? {
              tools: request.tools.map((t) => ({ type: "function", function: t })),
              tool_choice: request.toolChoice === "none" ? "none" : "auto",
            }
          : {}),
      };

      const onAbort = () => {
        quietly(() => active.interruptGenerate?.());
      };
      hooks.signal?.addEventListener("abort", onAbort, { once: true });

      try {
        let rawText = "";
        // Everything the model wrote, as WebLLM keeps it; and whether it sent thinking apart from it.
        let output = "";
        let separateThinking = false;
        let thinkingText = "";
        let finishReason: string | undefined;
        let usageRaw: unknown;
        const nativeCalls: ToolCall[] = [];
        const startInsideThink = isQwen35 && thinkingOn;

        if (hooks.onText || hooks.onThinking) {
          const stream = (await raceAbort(
            invoke(() =>
              active.chat.completions.create({
                ...reqBody,
                stream: true,
                stream_options: { include_usage: true },
              }),
            ),
            live,
            engineUnloadedError,
          )) as AsyncIterable<StreamChunk>;

          const thinkFilter = createThinkStreamFilter(
            (textDelta) => {
              rawText += textDelta;
              hooks.onText?.(textDelta);
            },
            (thinkDelta) => {
              thinkingText += thinkDelta;
              if (thinkingOn) hooks.onThinking?.(thinkDelta);
            },
            {
              startInsideThink,
              // A thinking model can close thinking with a </think> it quoted early: the reasoning
              // after it streams as text until the real </think>. That text was reasoning too: retract
              // it from the answer first, then report it once as thinking (as the OpenAI adapter does).
              ...(isThinkingModel
                ? {
                    onImplicitThinkClose: () => {
                      if (!rawText) return;
                      const promoted = rawText;
                      thinkingText += promoted;
                      rawText = "";
                      hooks.onTextRetract?.(promoted);
                      if (thinkingOn) hooks.onThinking?.(promoted);
                    },
                  }
                : {}),
            },
          );

          for await (const chunk of raceIterable(stream, live, engineUnloadedError)) {
            if (hooks.signal?.aborted) {
              throw hooks.signal.reason ?? new DOMException("Aborted", "AbortError");
            }
            // The final chunk (`choices: []`) carries usage, including web-llm's `extra` speeds.
            if (chunk.usage) usageRaw = chunk.usage;
            const choice = chunk.choices?.[0];
            if (!choice) continue;
            if (choice.finish_reason) finishReason = choice.finish_reason;

            const reasoningPiece =
              typeof choice.delta?.reasoning_content === "string"
                ? choice.delta.reasoning_content
                : typeof choice.delta?.reasoning === "string"
                  ? choice.delta.reasoning
                  : typeof choice.delta?.thinking === "string"
                    ? choice.delta.thinking
                    : "";
            if (reasoningPiece) {
              separateThinking = true;
              thinkingText += reasoningPiece;
              if (thinkingOn) hooks.onThinking?.(reasoningPiece);
            }

            const delta = choice.delta?.content;
            if (typeof delta === "string" && delta.length > 0) {
              output += delta;
              thinkFilter.push(delta);
            }
            if (Array.isArray(choice.delta?.tool_calls)) {
              for (const tc of choice.delta.tool_calls) {
                if (!tc.function?.name) continue;
                let parsedArgs: Record<string, unknown> = {};
                let problem: string | undefined;
                try {
                  parsedArgs = tc.function.arguments ? (JSON.parse(tc.function.arguments) as Record<string, unknown>) : {};
                } catch {
                  problem = "Malformed JSON tool arguments from WebLLM.";
                }
                nativeCalls.push({
                  id: tc.id,
                  name: tc.function.name,
                  args: parsedArgs,
                  source: "native",
                  ...(problem ? { problem } : {}),
                });
              }
            }
          }
          thinkFilter.flush();
          rawText = stripThinkTags(rawText);
        } else {
          const completion = (await raceAbort(
            invoke(() =>
              active.chat.completions.create({
                ...reqBody,
                stream: false,
              }),
            ),
            live,
            engineUnloadedError,
          )) as Completion;
          const first = completion.choices?.[0];
          output = first?.message?.content ?? "";
          const extracted = extractThinkingAndText(output, { startInsideThink });
          const explicitReasoning =
            typeof first?.message?.reasoning_content === "string"
              ? first.message.reasoning_content
              : typeof first?.message?.reasoning === "string"
                ? first.message.reasoning
                : typeof first?.message?.thinking === "string"
                  ? first.message.thinking
                  : "";
          separateThinking = explicitReasoning !== "";
          thinkingText = [explicitReasoning, extracted.thinking].filter(Boolean).join("\n\n");
          rawText = extracted.text;
          finishReason = first?.finish_reason ?? undefined;
          usageRaw = completion.usage;
          for (const tc of first?.message?.tool_calls ?? []) {
            if (!tc.function?.name) continue;
            let parsedArgs: Record<string, unknown> = {};
            let problem: string | undefined;
            try {
              parsedArgs = tc.function.arguments ? (JSON.parse(tc.function.arguments) as Record<string, unknown>) : {};
            } catch {
              problem = "Malformed JSON tool arguments from WebLLM.";
            }
            nativeCalls.push({
              id: tc.id,
              name: tc.function.name,
              args: parsedArgs,
              source: "native",
              ...(problem ? { problem } : {}),
            });
          }
        }

        const allowTools = request.toolChoice !== "none" && declaredNames.size > 0;
        const parsed = allowTools
          ? parseToolCallsFromText(rawText, nativeCalls.length > 0 ? nativeCalls : undefined)
          : { calls: [], cleanedText: rawText };

        const calls = parsed.calls.filter((c) => c.source !== "raw_json" || declaredNames.has(c.name));
        const finalText = calls.length > 0 ? parsed.cleanedText : rawText;
        const usage = wholeUsage(extractUsage(usageRaw), reusedTokens);
        // A reply that ended well is what WebLLM may go on from. One whose thinking came apart from its
        // text is not: what WebLLM keeps of it is not known.
        if (
          finishReason === "stop" &&
          !separateThinking &&
          usage?.inputTokens !== undefined &&
          usage.outputTokens !== undefined
        ) {
          heldChat = {
            engine: active,
            messages: messages.map((m) => JSON.stringify(m)),
            output,
            tokens: usage.inputTokens + usage.outputTokens,
          };
        }
        const trimmedThinking = thinkingOn ? thinkingText.trim() : "";

        const finish: ModelReply["finish"] =
          finishReason === "length"
            ? "cut"
            : finishReason === "content_filter"
              ? "filtered"
              : !finalText && calls.length === 0
                ? "empty"
                : "complete";

        return {
          text: finalText,
          ...(trimmedThinking ? { thinking: trimmedThinking } : {}),
          calls,
          ...(finishReason ? { finishReason } : {}),
          finish,
          ...(usage ? { usage } : {}),
          // Raw usage incl. web-llm's `extra` (prefill/decode tok/s, TTFT): read it with `readWebLlmSpeed`.
          ...(isRecord(usageRaw) ? { providerUsage: copyProviderUsage(usageRaw) } : {}),
        };
      } catch (err) {
        if (hooks.signal?.aborted) throw err;
        throw classifyWebLlmError(err);
      } finally {
        hooks.signal?.removeEventListener("abort", onAbort);
      }
    },
  };
}
