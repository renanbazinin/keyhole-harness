import { ModelRequestError } from "../core/errors.js";
import { createThinkStreamFilter, extractThinkingAndText } from "../core/thinking.js";
import { parseToolCallsFromText } from "../core/tool-parser.js";
import type {
  GenerateText,
  ModelAdapter,
  ModelCapabilities,
  ModelMessage,
  ModelReply,
  ModelRequest,
  ModelToolRound,
  ModelUsage,
  SendHooks,
  ToolCall,
  ToolDeclaration,
} from "../core/types.js";

/** Why testing / connecting to an OpenAI-compatible server failed. */
export type ConnectErrorCode =
  | "missing-url"
  | "missing-key"
  /** fetch() threw: server not running, blocked by CORS, or local-network permission denied. */
  | "unreachable"
  /** HTTP 401 / 403. */
  | "unauthorized"
  /** HTTP 404: usually a wrong base URL (missing /v1). */
  | "not-found"
  | "timeout"
  /** Not JSON or an unexpected shape. */
  | "bad-response"
  /** The server answered but lists no models. */
  | "no-models"
  /** Any other HTTP status (params.status). */
  | "http";

/**
 * The `SendHooks.onTextRetract` hook on its own (kept for existing imports; it is part of
 * `SendHooks` now, and `instrumentAdapter` in the Studio's src/state/run.ts always passes it).
 *
 * Some server chat templates open `<think>` inside the prompt (R1 distills on llama.cpp / LM Studio,
 * Qwen3 templates), so the model's reasoning streams as plain text until a lone `</think>` arrives.
 * At that point the adapter calls `onTextRetract(text)` with ALL text it streamed through `onText`
 * since the request started (or since the previous retraction); consumers remove it from the
 * visible answer. Right after, the same text is sent once through `onThinking` (when thinking is
 * enabled), so it is never shown in both places.
 */
export type TextRetractHooks = Pick<SendHooks, "onTextRetract">;

export type OpenAiProviderPresetId =
  | "ollama"
  | "lmstudio"
  | "llamacpp"
  | "openrouter"
  | "deepseek"
  | "openai"
  | "custom";

export type OpenAiProviderPreset = {
  id: OpenAiProviderPresetId;
  label: string;
  baseUrl: string;
  defaultModel: string;
  requiresApiKey: boolean;
  defaultContextTokens: number;
};

export const OPENAI_PROVIDER_PRESETS: readonly OpenAiProviderPreset[] = [
  {
    id: "ollama",
    label: "Ollama (Local)",
    baseUrl: "http://localhost:11434/v1",
    defaultModel: "qwen2.5:3b",
    requiresApiKey: false,
    defaultContextTokens: 8192,
  },
  {
    id: "lmstudio",
    label: "LM Studio (Local)",
    baseUrl: "http://localhost:1234/v1",
    defaultModel: "qwen2.5-3b-instruct",
    requiresApiKey: false,
    defaultContextTokens: 8192,
  },
  {
    id: "llamacpp",
    label: "llama.cpp Server",
    baseUrl: "http://localhost:8080/v1",
    defaultModel: "local-model",
    requiresApiKey: false,
    defaultContextTokens: 8192,
  },
  {
    id: "openrouter",
    label: "OpenRouter",
    baseUrl: "https://openrouter.ai/api/v1",
    defaultModel: "qwen/qwen-2.5-7b-instruct",
    requiresApiKey: true,
    defaultContextTokens: 32768,
  },
  {
    id: "deepseek",
    label: "DeepSeek API",
    baseUrl: "https://api.deepseek.com/v1",
    defaultModel: "deepseek-chat",
    requiresApiKey: true,
    defaultContextTokens: 65536,
  },
  {
    id: "openai",
    label: "OpenAI API",
    baseUrl: "https://api.openai.com/v1",
    defaultModel: "gpt-4o-mini",
    requiresApiKey: true,
    defaultContextTokens: 128000,
  },
];

export type OpenAiAdapterOptions = {
  model: string;
  baseUrl?: string;
  url?: string;
  apiKey?: string | (() => string | Promise<string>);
  headers?: Record<string, string>;
  systemRole?: "system" | "developer";
  stream?: boolean;
  contextTokens?: number;
  maxRequestBytes?: number;
  tokenScale?: number;
  /** The most the model may write in one reply (`capabilities.outputTokens`). A loop request asks for
   *  the room left in the window, at most this, as `max_tokens`; a server that refuses it gets the
   *  request once more without it (see `createOpenAiAdapter`). Set it to the model's output limit, so
   *  the loop never asks for more than the model may write and is not refused for that. */
  outputTokens?: number;
  timeoutMs?: number;
  idleTimeoutMs?: number;
  temperature?: number;
  enableThinking?: boolean;
  body?: Record<string, unknown>;
  id?: string;
  name?: string;
  fetch?: typeof fetch;
};

type JsonObject = Record<string, unknown>;

type WireMessage = {
  role: string;
  content: string | null;
  tool_calls?: Array<{
    id: string;
    type: "function";
    function: { name: string; arguments: string };
  }>;
  tool_call_id?: string;
  reasoning_content?: string;
  reasoning?: string;
  reasoning_details?: unknown[];
};

const DEFAULT_BASE_URL = "http://localhost:11434/v1";
const DEFAULT_TIMEOUT_MS = 180_000;
const DEFAULT_IDLE_TIMEOUT_MS = 90_000;

let callSeq = 0;
function nextCallId(): string {
  callSeq += 1;
  return `call_${Date.now().toString(36)}_${callSeq}`;
}

function parseJsonObjectLenient(raw: unknown): { args: Record<string, unknown>; problem?: string } {
  if (raw !== null && typeof raw === "object" && !Array.isArray(raw)) {
    return { args: raw as Record<string, unknown> };
  }
  if (typeof raw !== "string") {
    return { args: {} };
  }
  const trimmed = raw.trim();
  if (!trimmed) return { args: {} };
  try {
    const parsed = JSON.parse(trimmed);
    if (parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)) {
      return { args: parsed as Record<string, unknown> };
    }
    return { args: {}, problem: "Tool arguments must be a JSON object." };
  } catch {
    // Attempt minor repair for trailing commas before closing brace/bracket
    const repaired = trimmed.replace(/,\s*([}\]])/g, "$1");
    try {
      const parsed = JSON.parse(repaired);
      if (parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)) {
        return { args: parsed as Record<string, unknown> };
      }
    } catch {
      // Unrecoverable
    }
    return { args: {}, problem: `Malformed JSON arguments: ${trimmed.slice(0, 120)}` };
  }
}

function extractTextContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((part) => {
      if (part && typeof part === "object" && (part as JsonObject).type === "text") {
        const text = (part as JsonObject).text;
        return typeof text === "string" ? text : "";
      }
      return "";
    })
    .join("");
}

function extractReasoningDelta(obj: Record<string, unknown>): string {
  if (typeof obj.reasoning_content === "string" && obj.reasoning_content) {
    return obj.reasoning_content;
  }
  if (typeof obj.reasoning === "string" && obj.reasoning) {
    return obj.reasoning;
  }
  if (typeof obj.thinking === "string" && obj.thinking) {
    return obj.thinking;
  }
  if (Array.isArray(obj.reasoning_details)) {
    const pieces = obj.reasoning_details
      .map((item) => {
        if (!item || typeof item !== "object") return "";
        const rec = item as JsonObject;
        if (typeof rec.text === "string") return rec.text;
        if (typeof rec.summary === "string") return rec.summary;
        return "";
      })
      .filter(Boolean);
    if (pieces.length > 0) return pieces.join("");
  }
  return "";
}

function extractUsage(raw: unknown): Partial<ModelUsage> | undefined {
  if (!raw || typeof raw !== "object") return undefined;
  const u = raw as Record<string, unknown>;
  const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : undefined);
  const promptDetails = u.prompt_tokens_details as Record<string, unknown> | undefined;
  const compDetails = u.completion_tokens_details as Record<string, unknown> | undefined;

  const inputTokens = num(u.prompt_tokens) ?? num(u.input_tokens);
  const outputTokens = num(u.completion_tokens) ?? num(u.output_tokens);
  const cachedInputTokens = num(promptDetails?.cached_tokens) ?? num(u.prompt_cache_hit_tokens);
  const thoughtTokens = num(compDetails?.reasoning_tokens);

  if (
    inputTokens === undefined &&
    outputTokens === undefined &&
    cachedInputTokens === undefined &&
    thoughtTokens === undefined
  ) {
    return undefined;
  }

  return {
    ...(inputTokens !== undefined ? { inputTokens } : {}),
    ...(cachedInputTokens !== undefined ? { cachedInputTokens } : {}),
    ...(outputTokens !== undefined ? { outputTokens } : {}),
    ...(thoughtTokens !== undefined ? { thoughtTokens } : {}),
  };
}

function mapFinishReason(reason: unknown): ModelReply["finish"] {
  if (reason === "stop" || reason === "tool_calls" || reason === "function_call") return "complete";
  if (reason === "length") return "cut";
  if (reason === "content_filter") return "filtered";
  return undefined;
}

function joinConsecutiveUserTurns(messages: WireMessage[]): WireMessage[] {
  const out: WireMessage[] = [];
  for (const msg of messages) {
    const prev = out[out.length - 1];
    if (prev && prev.role === "user" && msg.role === "user") {
      prev.content = [prev.content ?? "", msg.content ?? ""].filter(Boolean).join("\n\n");
    } else {
      out.push(msg);
    }
  }
  return out;
}

/** The tools as the request body carries them. */
function wireTools(tools: readonly ToolDeclaration[]): Array<{ type: "function"; function: ToolDeclaration }> {
  return tools.map((decl) => ({ type: "function", function: decl }));
}

function toWireMessages(request: ModelRequest, systemRole: "system" | "developer"): WireMessage[] {
  const out: WireMessage[] = [];
  if (request.system) {
    out.push({ role: systemRole, content: request.system });
  }
  let roundNum = 0;
  for (const msg of request.messages) {
    if (msg.role !== "tools") {
      out.push({
        role: msg.role,
        content: msg.parts.map((p) => p.text).filter(Boolean).join("\n\n"),
      });
      continue;
    }
    roundNum += 1;
    const round: ModelToolRound = msg;
    const idOf = (call: ToolCall, idx: number) => call.id ?? `call_${roundNum}_${idx + 1}`;
    const assistantMsg: WireMessage =
      round.raw && typeof round.raw === "object"
        ? (round.raw as WireMessage)
        : {
            role: "assistant",
            content: null,
            tool_calls: round.calls.map((call, idx) => ({
              id: idOf(call, idx),
              type: "function",
              function: {
                name: call.name,
                arguments: JSON.stringify(call.args ?? {}),
              },
            })),
          };
    out.push(assistantMsg);
    for (let idx = 0; idx < round.answers.length; idx++) {
      const answer = round.answers[idx]!;
      out.push({
        role: "tool",
        tool_call_id: idOf(answer.call, idx),
        content: JSON.stringify(answer.result),
      });
    }
  }
  return joinConsecutiveUserTurns(out);
}

function parseRetryAfterMs(headers: Headers): number | undefined {
  const raw = headers.get("retry-after");
  if (!raw) return undefined;
  const seconds = Number(raw);
  if (Number.isFinite(seconds) && seconds > 0) return Math.round(seconds * 1000);
  const dateMs = Date.parse(raw);
  if (Number.isFinite(dateMs)) {
    const delta = dateMs - Date.now();
    return delta > 0 ? delta : undefined;
  }
  return undefined;
}

async function buildHttpError(response: Response): Promise<ModelRequestError> {
  const retryAfterMs = parseRetryAfterMs(response.headers);
  const rawText = await response.text().catch(() => "");
  let message = `OpenAI-compatible endpoint returned HTTP ${response.status}.`;
  let code: string | undefined;
  let kindOverride: ModelRequestError["kind"] | undefined;

  try {
    const parsed = JSON.parse(rawText) as unknown;
    const body = (Array.isArray(parsed) ? parsed[0] : parsed) as Record<string, unknown> | null;
    if (body && typeof body === "object") {
      const errObj = (body.error && typeof body.error === "object" ? body.error : undefined) as
        | Record<string, unknown>
        | undefined;
      if (typeof body.error === "string" && body.error) message = body.error;
      else if (typeof errObj?.message === "string" && errObj.message) message = errObj.message;
      else if (typeof body.message === "string" && body.message) message = body.message;
      else if (typeof body.detail === "string" && body.detail) message = body.detail;

      if (typeof errObj?.code === "string") code = errObj.code;
      else if (typeof body.code === "string") code = body.code;

      if (errObj?.type === "insufficient_quota") kindOverride = "quota";
    }
  } catch {
    if (rawText.trim()) message = rawText.trim().slice(0, 400);
  }

  return new ModelRequestError(message, response.status, {
    ...(retryAfterMs !== undefined ? { retryAfterMs } : {}),
    ...(code ? { code } : {}),
    ...(kindOverride ? { kind: kindOverride } : {}),
  });
}

const STREAM_OPTIONS_REFUSAL = /stream_options/i;
/** A refused max_tokens: the field by one of its names (more than the model may write, or a model
 *  that wants another name for it; Google's servers call it maxOutputTokens or max_output_tokens), or
 *  a prompt and output over the window ("… in the completion", "… in the output"). */
const MAX_TOKENS_REFUSAL =
  /max_tokens|max_completion_tokens|max_new_tokens|max_output_tokens|maxOutputTokens|in the completion|in the output/i;

/** The server refused a field of the request: an HTTP 400 or 422 whose message matches `pattern`. */
function refusesField(error: unknown, pattern: RegExp): boolean {
  return error instanceof ModelRequestError && (error.status === 400 || error.status === 422) && pattern.test(error.message);
}

function classifyFetchError(error: unknown, timedOut: boolean, baseUrl: string): ModelRequestError {
  if (error instanceof ModelRequestError) return error;
  if (timedOut) {
    return new ModelRequestError("Model request timed out waiting for response.", 0, {
      kind: "timeout",
      cause: error,
    });
  }
  const msg = error instanceof Error ? error.message : String(error);
  const hint = baseUrl.includes("localhost") || baseUrl.includes("127.0.0.1")
    ? " Ensure the local server is running and CORS is enabled."
    : "";
  return new ModelRequestError(`Could not reach ${baseUrl}: ${msg}.${hint}`, 0, {
    kind: "unreachable",
    cause: error,
  });
}

async function* readSseEvents(
  body: ReadableStream<Uint8Array>,
  onPulse: () => void,
  onDone: () => void,
  signal?: AbortSignal,
): AsyncGenerator<Record<string, unknown>> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const abortListener = () => {
    void reader.cancel().catch(() => undefined);
  };
  signal?.addEventListener("abort", abortListener, { once: true });

  try {
    while (true) {
      if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");
      const { value, done } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        onPulse();
        buffer += decoder.decode(value, { stream: true });
      }

      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? "";

      let dataLines: string[] = [];
      for (const line of lines) {
        if (line === "") {
          if (dataLines.length > 0) {
            const payload = dataLines.join("\n").trim();
            dataLines = [];
            if (payload === "[DONE]") {
              onDone();
              return;
            }
            if (payload) {
              yield JSON.parse(payload) as Record<string, unknown>;
            }
          }
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
      // Put incomplete event data lines back at front of buffer if no blank line arrived yet
      if (dataLines.length > 0) {
        buffer = `${dataLines.map((l) => `data: ${l}`).join("\n")}\n${buffer}`;
      }
    }

    buffer += decoder.decode();
    if (buffer.trim()) {
      for (const line of buffer.split(/\r?\n/)) {
        if (line.startsWith("data:")) {
          const payload = line.slice(5).trim();
          if (payload === "[DONE]") {
            onDone();
            return;
          }
          if (payload) {
            yield JSON.parse(payload) as Record<string, unknown>;
          }
        }
      }
    }
  } finally {
    signal?.removeEventListener("abort", abortListener);
    reader.releaseLock();
  }
}

export type OpenAiModelListResult =
  | { ok: true; models: string[] }
  | {
      ok: false;
      models: string[];
      /** What went wrong, for the UI to translate. */
      code: ConnectErrorCode;
      /** Raw technical detail (English, from the browser or the server) for a "Details" disclosure. */
      error: string;
      /** HTTP status, when the server answered. */
      status?: number;
    };

const MODEL_LIST_DEFAULT_TIMEOUT_MS = 8000;

function isAbortLike(error: unknown): boolean {
  const name = (error as { name?: unknown } | null)?.name;
  return name === "AbortError" || name === "TimeoutError";
}

function bodySnippet(raw: string): string {
  const flat = raw.replace(/\s+/g, " ").trim();
  return flat.length > 200 ? `${flat.slice(0, 200)}…` : flat;
}

/**
 * Connection test for OpenAI-compatible servers: `GET {baseUrl}/models` (Ollama, LM Studio,
 * llama.cpp, OpenRouter, OpenAI…). Never throws. On failure it returns a `ConnectErrorCode` plus the
 * raw detail: fetch failed (server down, CORS, local-network permission) → "unreachable"; our timeout
 * or the caller's abort → "timeout"; 401 / 403 → "unauthorized"; 404 → "not-found"; other non-2xx →
 * "http" (with `status`); a body that is not JSON or has neither a `data` nor a `models` array →
 * "bad-response". A server that answers with an empty list stays `{ ok: true, models: [] }`.
 */
export async function listOpenAiModels(options: {
  baseUrl: string;
  apiKey?: string;
  timeoutMs?: number;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
}): Promise<OpenAiModelListResult> {
  const baseUrl = options.baseUrl.trim().replace(/\/+$/, "");
  if (!baseUrl) return { ok: false, models: [], code: "missing-url", error: "No server URL was given." };
  const fetchImpl = options.fetchImpl ?? (typeof fetch !== "undefined" ? fetch.bind(globalThis) : undefined);
  if (!fetchImpl) {
    return { ok: false, models: [], code: "unreachable", error: "fetch is unavailable in this environment." };
  }

  const timeoutMs = options.timeoutMs ?? MODEL_LIST_DEFAULT_TIMEOUT_MS;
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const relay = () => controller.abort();
  if (options.signal?.aborted) controller.abort();
  else options.signal?.addEventListener("abort", relay, { once: true });

  const stopped = (error: unknown): boolean => timedOut || controller.signal.aborted || isAbortLike(error);
  const stoppedDetail = (error: unknown): string =>
    timedOut
      ? `No answer from ${baseUrl} within ${timeoutMs} ms.`
      : `Request to ${baseUrl} was aborted${error instanceof Error && error.message ? ` (${error.message})` : ""}.`;

  try {
    let res: Response;
    try {
      res = await fetchImpl(`${baseUrl}/models`, {
        method: "GET",
        headers: {
          Accept: "application/json",
          ...(options.apiKey?.trim() ? { Authorization: `Bearer ${options.apiKey.trim()}` } : {}),
        },
        signal: controller.signal,
      });
    } catch (err) {
      if (stopped(err)) return { ok: false, models: [], code: "timeout", error: stoppedDetail(err) };
      const msg = err instanceof Error ? err.message : String(err);
      return { ok: false, models: [], code: "unreachable", error: `Could not reach ${baseUrl}: ${msg}` };
    }

    if (!res.ok) {
      const status = res.status;
      const raw = await res.text().catch(() => "");
      const snippet = bodySnippet(raw);
      const code: ConnectErrorCode =
        status === 401 || status === 403 ? "unauthorized" : status === 404 ? "not-found" : "http";
      const statusLine = `HTTP ${status}${res.statusText ? ` ${res.statusText}` : ""}`;
      return { ok: false, models: [], code, error: snippet ? `${statusLine}: ${snippet}` : statusLine, status };
    }

    let raw: string;
    try {
      raw = await res.text();
    } catch (err) {
      if (stopped(err)) return { ok: false, models: [], code: "timeout", error: stoppedDetail(err) };
      const msg = err instanceof Error ? err.message : String(err);
      return { ok: false, models: [], code: "unreachable", error: `Reading the answer from ${baseUrl} failed: ${msg}` };
    }

    let json: unknown;
    try {
      json = JSON.parse(raw);
    } catch {
      const snippet = bodySnippet(raw);
      return {
        ok: false,
        models: [],
        code: "bad-response",
        error: snippet ? `The answer is not JSON: ${snippet}` : "The answer was empty.",
        status: res.status,
      };
    }
    const body = json !== null && typeof json === "object" && !Array.isArray(json) ? (json as Record<string, unknown>) : null;
    const data = body?.data;
    const listed = body?.models;
    const rows: unknown[] | null = Array.isArray(data) ? data : Array.isArray(listed) ? listed : null;
    if (!rows) {
      return {
        ok: false,
        models: [],
        code: "bad-response",
        error: `Unexpected answer (no "data" or "models" list): ${bodySnippet(raw)}`,
        status: res.status,
      };
    }
    const models = [
      ...new Set(
        rows
          .map((r) => {
            if (typeof r === "string") return r;
            const rec = (r ?? {}) as { id?: unknown; name?: unknown; model?: unknown };
            return typeof rec.id === "string" ? rec.id : typeof rec.model === "string" ? rec.model : typeof rec.name === "string" ? rec.name : "";
          })
          .filter((id): id is string => Boolean(id)),
      ),
    ].sort((a, b) => a.localeCompare(b));
    return { ok: true, models };
  } finally {
    clearTimeout(timer);
    options.signal?.removeEventListener("abort", relay);
  }
}

/**
 * Browser-native OpenAI-compatible adapter supporting Ollama, LM Studio, llama.cpp,
 * OpenRouter, DeepSeek, and OpenAI via `fetch` with SSE streaming and non-streaming fallback.
 *
 * It ignores `ModelRequest.thinking`: these servers share no way to switch a model's thinking off,
 * so it does not claim `capabilities.switchesThinkingOff`, and the harness stops such thinking only
 * when it loops. Thinking is still reported through `onThinking` (unless `enableThinking` is false).
 *
 * It sends a request's output limit as `max_tokens`: the loop's `maxOutputTokens`, or the cap a
 * `generateText` call gives. A server may refuse it, with an HTTP 400 or 422 whose message names the
 * field or says "in the completion" or "in the output": more than the model may write, a prompt and
 * output over the window, or a model that wants another name for the field. The same request then
 * goes once more without `max_tokens`. If that one goes through, the server is taken to refuse that
 * value: from then on a request that asks for as much or more goes without `max_tokens`, and a
 * smaller one still carries it. If it fails, its error is thrown and nothing is learned, so a prompt
 * over the window alone comes back as the context overflow it is. Each refusal costs a request. With
 * `outputTokens` set to the model's output limit, the loop never asks for more than the model may
 * write, so no request is refused for that.
 */
export function createOpenAiAdapter(options: OpenAiAdapterOptions): ModelAdapter {
  const fetchImpl = options.fetch ?? fetch;
  const baseUrl = (options.baseUrl ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
  const endpointUrl = options.url ?? `${baseUrl}/chat/completions`;
  const systemRole = options.systemRole ?? "system";
  const idleTimeoutMs = options.idleTimeoutMs ?? DEFAULT_IDLE_TIMEOUT_MS;
  const totalTimeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const enableThinking = options.enableThinking !== false;

  let sendStreamOptions = !(options.body && "stream_options" in options.body);
  // The smallest max_tokens the server refused while it took the same request without it: a request
  // that asks for this much or more goes without max_tokens (see `postRefusable`).
  let refusedMaxTokens = Number.POSITIVE_INFINITY;

  const resolveHeaders = async (): Promise<Record<string, string>> => {
    const key = typeof options.apiKey === "function" ? await options.apiKey() : options.apiKey;
    return {
      "Content-Type": "application/json",
      ...(key ? { Authorization: `Bearer ${key}` } : {}),
      ...options.headers,
    };
  };

  const capabilities: ModelCapabilities = {
    contextTokens: options.contextTokens ?? 8192,
    ...(options.maxRequestBytes ? { maxRequestBytes: options.maxRequestBytes } : {}),
    ...(options.tokenScale ? { tokenScale: options.tokenScale } : {}),
    ...(options.outputTokens ? { outputTokens: options.outputTokens } : {}),
    supportsTools: true,
    supportsStreaming: options.stream !== false,
    // The tools as they go: each declaration in its `{"type":"function","function":…}`. The words
    // the server's chat template puts around the list are not here; the loop learns them from the
    // replies' counts of their requests.
    toolListText: (tools) => JSON.stringify(wireTools(tools)),
  };

  const buildBody = (
    request: ModelRequest,
    stream: boolean,
    includeUsage: boolean,
    maxTokens: number | undefined,
  ): Record<string, unknown> => {
    const mustAnswer = request.toolChoice === "none";
    const hasTools = Boolean(request.tools && request.tools.length > 0);
    return {
      model: options.model,
      messages: toWireMessages(request, systemRole),
      ...(hasTools
        ? {
            tools: wireTools(request.tools!),
            ...(mustAnswer ? { tool_choice: "none" } : { tool_choice: "auto" }),
          }
        : {}),
      ...(maxTokens !== undefined ? { max_tokens: maxTokens } : {}),
      ...(request.temperature !== undefined
        ? { temperature: request.temperature }
        : options.temperature !== undefined
          ? { temperature: options.temperature }
          : {}),
      ...(stream
        ? {
            stream: true,
            ...(includeUsage ? { stream_options: { include_usage: true } } : {}),
          }
        : { stream: false }),
      ...options.body,
    };
  };

  async function postWithTimeout(
    body: Record<string, unknown>,
    callerSignal?: AbortSignal,
  ): Promise<{ response: Response; resetIdle: () => void; stopTimers: () => void; didTimeout: () => boolean }> {
    const controller = new AbortController();
    let timedOut = false;

    const onCallerAbort = () => {
      controller.abort(callerSignal?.reason ?? new DOMException("Aborted", "AbortError"));
    };
    if (callerSignal) {
      if (callerSignal.aborted) {
        onCallerAbort();
      } else {
        callerSignal.addEventListener("abort", onCallerAbort, { once: true });
      }
    }

    let idleTimer: ReturnType<typeof setTimeout> | undefined;
    let totalTimer: ReturnType<typeof setTimeout> | undefined;

    const armIdle = () => {
      if (idleTimer !== undefined) clearTimeout(idleTimer);
      if (idleTimeoutMs > 0) {
        idleTimer = setTimeout(() => {
          timedOut = true;
          controller.abort(new Error("Idle timeout"));
        }, idleTimeoutMs);
      }
    };

    if (totalTimeoutMs > 0) {
      totalTimer = setTimeout(() => {
        timedOut = true;
        controller.abort(new Error("Total request timeout"));
      }, totalTimeoutMs);
    }
    armIdle();

    const stopTimers = () => {
      if (idleTimer !== undefined) clearTimeout(idleTimer);
      if (totalTimer !== undefined) clearTimeout(totalTimer);
      callerSignal?.removeEventListener("abort", onCallerAbort);
    };

    let response: Response;
    try {
      const headers = await resolveHeaders();
      response = await fetchImpl(endpointUrl, {
        method: "POST",
        headers,
        body: JSON.stringify(body),
        signal: controller.signal,
      });
    } catch (err) {
      stopTimers();
      if (callerSignal?.aborted) throw err;
      throw classifyFetchError(err, timedOut, endpointUrl);
    }

    if (!response.ok) {
      stopTimers();
      throw await buildHttpError(response);
    }

    return {
      response,
      resetIdle: armIdle,
      stopTimers,
      didTimeout: () => timedOut,
    };
  }

  /**
   * Posts the body `bodyOf` builds: with `max_tokens` = `outputTokens`, unless the server refused as
   * much before. A field the server refuses (see `refusesField`) is left out and the request sent
   * again, once for each field: stream_options, which later requests then leave out too, and
   * max_tokens. If the request then goes through without max_tokens, the server is taken to refuse
   * that value; if it fails, its error is thrown as it is and nothing is learned. A refused request
   * is not sent again once the caller has aborted: the abort is thrown, not the refusal.
   */
  async function postRefusable(
    bodyOf: (maxTokens: number | undefined, streamOptions: boolean) => Record<string, unknown>,
    outputTokens: number | undefined,
    wantStreamOptions: boolean,
    signal: AbortSignal | undefined,
  ): Promise<Awaited<ReturnType<typeof postWithTimeout>>> {
    let maxTokens = outputTokens !== undefined && outputTokens < refusedMaxTokens ? outputTokens : undefined;
    let refused: number | undefined;
    while (true) {
      const streamOptions = wantStreamOptions && sendStreamOptions;
      try {
        const handle = await postWithTimeout(bodyOf(maxTokens, streamOptions), signal);
        if (refused !== undefined) refusedMaxTokens = Math.min(refusedMaxTokens, refused);
        return handle;
      } catch (err) {
        const refusesStreamOptions = streamOptions && refusesField(err, STREAM_OPTIONS_REFUSAL);
        const refusesMaxTokens = !refusesStreamOptions && maxTokens !== undefined && refusesField(err, MAX_TOKENS_REFUSAL);
        if (!refusesStreamOptions && !refusesMaxTokens) throw err;
        if (refusesStreamOptions) sendStreamOptions = false;
        if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");
        if (refusesMaxTokens) {
          refused = maxTokens;
          maxTokens = undefined;
        }
      }
    }
  }

  function parseReplyFromMessage(
    msgObj: Record<string, unknown>,
    finishReason: unknown,
    usageRaw: unknown,
    request: ModelRequest,
  ): ModelReply {
    const rawContent =
      extractTextContent(msgObj.content) ||
      (typeof msgObj.refusal === "string" ? msgObj.refusal : "");
    const extracted = extractThinkingAndText(rawContent);
    const rawText = extracted.text;
    const explicitReasoning = extractReasoningDelta(msgObj);
    const thinking = enableThinking
      ? [explicitReasoning.trim(), extracted.thinking].filter(Boolean).join("\n\n")
      : "";

    const rawToolCalls = Array.isArray(msgObj.tool_calls) ? (msgObj.tool_calls as Array<Record<string, unknown>>) : [];
    const cutOffMsg =
      finishReason === "length"
        ? "Tool call was cut off at output token limit; retry with smaller arguments."
        : undefined;

    const nativeCalls: ToolCall[] = [];
    for (const tc of rawToolCalls) {
      const fn = tc.function as Record<string, unknown> | undefined;
      const name = typeof fn?.name === "string" ? fn.name : "";
      if (!name) continue;
      const id = typeof tc.id === "string" && tc.id ? tc.id : nextCallId();
      tc.id = id;
      const parsed = parseJsonObjectLenient(fn?.arguments);
      const problem = parsed.problem ?? cutOffMsg;
      nativeCalls.push({
        id,
        name,
        args: parsed.args,
        source: "native",
        ...(problem ? { problem } : {}),
      });
    }

    const declaredNames = new Set((request.tools ?? []).map((t) => t.name));
    const allowTools = request.toolChoice !== "none" && declaredNames.size > 0;
    const parsedFromText =
      allowTools && nativeCalls.length === 0
        ? parseToolCallsFromText(rawText)
        : { calls: nativeCalls, cleanedText: rawText };

    const calls =
      nativeCalls.length > 0
        ? nativeCalls
        : parsedFromText.calls.filter((c) => c.source !== "raw_json" || declaredNames.has(c.name));
    const text = calls.length > 0 && nativeCalls.length === 0 ? parsedFromText.cleanedText : rawText;

    const usage = extractUsage(usageRaw);
    const finish = mapFinishReason(finishReason) ?? (!text && calls.length === 0 ? "empty" : undefined);

    return {
      text,
      ...(thinking ? { thinking } : {}),
      calls,
      raw: msgObj,
      ...(typeof finishReason === "string" ? { finishReason } : {}),
      ...(finish ? { finish } : {}),
      ...(usage ? { usage } : {}),
      ...(usageRaw && typeof usageRaw === "object" ? { providerUsage: usageRaw as Record<string, unknown> } : {}),
    };
  }

  const generateText: GenerateText = async ({ system, prompt, maxOutputTokens, signal, onTruncated, onUsage }) => {
    const req: ModelRequest = {
      system,
      messages: [{ role: "user", parts: [{ text: prompt }] }],
    };
    const handle = await postRefusable((maxTokens) => buildBody(req, false, false, maxTokens), maxOutputTokens, false, signal);
    try {
      const data = (await handle.response.json()) as Record<string, unknown>;
      const choices = Array.isArray(data.choices) ? (data.choices as Array<Record<string, unknown>>) : [];
      const first = choices[0] ?? {};
      const msg = (first.message ?? {}) as Record<string, unknown>;
      if (first.finish_reason === "length") onTruncated?.();
      const usage = extractUsage(data.usage);
      if (usage) onUsage?.(usage);
      return extractTextContent(msg.content);
    } catch (err) {
      if (signal?.aborted) throw err;
      throw classifyFetchError(err, handle.didTimeout(), endpointUrl);
    } finally {
      handle.stopTimers();
    }
  };

  return {
    id: options.id ?? options.model,
    name: options.name ?? options.model,
    capabilities,
    generateText,

    async send(request: ModelRequest, hooks: SendHooks = {}): Promise<ModelReply> {
      const wantStream = Boolean(hooks.onText || hooks.onThinking) && options.stream !== false;
      const handle = await postRefusable(
        (maxTokens, streamOptions) => buildBody(request, wantStream, streamOptions, maxTokens),
        request.maxOutputTokens,
        wantStream,
        hooks.signal,
      );

      try {
        const contentType = handle.response.headers.get("content-type") ?? "";
        const isSse = wantStream && Boolean(handle.response.body) && !contentType.includes("application/json");

        if (!isSse) {
          const data = (await handle.response.json()) as Record<string, unknown>;
          if (data.error && typeof data.error === "object") {
            const errObj = data.error as Record<string, unknown>;
            throw new ModelRequestError(
              String(errObj.message ?? "Provider returned an error in response body."),
              500,
              { code: typeof errObj.code === "string" ? errObj.code : undefined },
            );
          }
          const choices = Array.isArray(data.choices) ? (data.choices as Array<Record<string, unknown>>) : [];
          const first = choices[0] ?? {};
          const msgObj = (first.message ?? { role: "assistant", content: null }) as Record<string, unknown>;
          const reply = parseReplyFromMessage(msgObj, first.finish_reason, data.usage, request);
          if (reply.thinking) hooks.onThinking?.(reply.thinking);
          if (reply.text) hooks.onText?.(reply.text);
          return reply;
        }

        // SSE streaming path
        let text = "";
        let explicitReasoning = "";
        let inlineThinking = "";
        let refusal = "";
        let finishReason: unknown;
        let usageRaw: unknown;
        let streamDone = false;

        const thinkFilter = createThinkStreamFilter(
          (cleanDelta) => {
            text += cleanDelta;
            hooks.onText?.(cleanDelta);
          },
          (thinkDelta) => {
            inlineThinking += thinkDelta;
            if (enableThinking) hooks.onThinking?.(thinkDelta);
          },
          {
            onImplicitThinkClose: () => {
              if (text) {
                // Everything streamed so far was reasoning (the prompt template opened <think>).
                // Retract it from the answer first, then report it once as reasoning.
                const promoted = text;
                inlineThinking += promoted;
                text = "";
                hooks.onTextRetract?.(promoted);
                if (enableThinking) hooks.onThinking?.(promoted);
              }
            },
          },
        );

        type StreamToolCall = {
          id: string;
          type: "function";
          function: { name: string; arguments: string };
        };
        const toolCalls: StreamToolCall[] = [];

        for await (const chunk of readSseEvents(
          handle.response.body!,
          handle.resetIdle,
          () => {
            streamDone = true;
          },
          hooks.signal,
        )) {
          if (chunk.error && typeof chunk.error === "object") {
            const errObj = chunk.error as Record<string, unknown>;
            throw new ModelRequestError(
              String(errObj.message ?? "Stream error from provider."),
              typeof errObj.code === "number" ? errObj.code : 500,
              { code: typeof errObj.code === "string" ? errObj.code : undefined },
            );
          }
          if (chunk.usage) usageRaw = chunk.usage;
          const choices = Array.isArray(chunk.choices) ? (chunk.choices as Array<Record<string, unknown>>) : [];
          const choice = choices[0];
          if (!choice) continue;

          if (choice.finish_reason !== undefined && choice.finish_reason !== null) {
            finishReason = choice.finish_reason;
          }

          const delta = (choice.delta ?? {}) as Record<string, unknown>;
          const reasoningPiece = extractReasoningDelta(delta);
          if (reasoningPiece) {
            explicitReasoning += reasoningPiece;
            if (enableThinking) hooks.onThinking?.(reasoningPiece);
          }
          const piece = extractTextContent(delta.content);
          if (piece) {
            thinkFilter.push(piece);
          }
          if (typeof delta.refusal === "string") refusal += delta.refusal;

          if (Array.isArray(delta.tool_calls)) {
            for (const rawPart of delta.tool_calls as Array<Record<string, unknown>>) {
              const last = toolCalls[toolCalls.length - 1];
              const idx =
                typeof rawPart.index === "number"
                  ? rawPart.index
                  : toolCalls.length === 0 || (typeof rawPart.id === "string" && rawPart.id !== last?.id)
                    ? toolCalls.length
                    : toolCalls.length - 1;

              const slot = (toolCalls[idx] ??= {
                id: typeof rawPart.id === "string" && rawPart.id ? rawPart.id : nextCallId(),
                type: "function",
                function: { name: "", arguments: "" },
              });
              if (typeof rawPart.id === "string" && rawPart.id && !slot.id) {
                slot.id = rawPart.id;
              }
              const fn = rawPart.function as Record<string, unknown> | undefined;
              if (typeof fn?.name === "string" && fn.name !== slot.function.name) {
                slot.function.name += fn.name;
              }
              if (typeof fn?.arguments === "string") {
                slot.function.arguments += fn.arguments;
              }
            }
          }
        }

        thinkFilter.flush();

        if (!streamDone && finishReason === undefined && !text && !explicitReasoning && !inlineThinking && toolCalls.length === 0) {
          throw new ModelRequestError("Stream ended before any response or finish reason arrived.", 0, {
            kind: "unreachable",
          });
        }

        if (!text && refusal) {
          text = refusal;
          hooks.onText?.(refusal);
        }

        const compactCalls = toolCalls.filter(Boolean);
        const combinedReasoning = enableThinking ? [explicitReasoning.trim(), inlineThinking.trim()].filter(Boolean).join("\n\n") : "";
        const rawMessage: Record<string, unknown> = {
          role: "assistant",
          content: text || null,
          ...(combinedReasoning ? { reasoning_content: combinedReasoning } : {}),
          ...(compactCalls.length > 0 ? { tool_calls: compactCalls } : {}),
        };

        return parseReplyFromMessage(rawMessage, finishReason, usageRaw, request);
      } catch (err) {
        if (hooks.signal?.aborted) throw err;
        throw classifyFetchError(err, handle.didTimeout(), endpointUrl);
      } finally {
        handle.stopTimers();
      }
    },
  };
}
