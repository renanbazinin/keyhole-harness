import type { ModelErrorClass, ModelErrorKind } from "./types.js";

const OVERFLOW_WORDING = [
  /context[_ ]length[_ ]exceeded/i,
  /maximum context length/i,
  /prompt is too long/i,
  /input token count\b.{0,40}\bexceeds/i,
  /input token count is [\d,]+ but/i,
  /model only supports up to/i,
  /exceeds? the maximum number of tokens/i,
  /maximum context (?:size|window)/i,
  /too large for (?:the )?model with [\d,]+ maximum context/i,
  /exceeds? (?:the )?(?:available |model'?s? )?context (?:size|window|length)/i,
  /request payload size exceeds/i,
  /reduce the length of the messages/i,
  /input tokens? exceeds?/i,
  /request_too_large/i,
  /exceed context limit/i,
  /`?inputs`? tokens \+ `?max_new_tokens`? must be <=/i,
  /`?inputs`? must have less than [\d,]+ tokens/i,
  /loaded with context length of only/i,
  /tokens to keep from the initial prompt is greater than the context length/i,
  /input is too long for (?:the )?(?:requested )?model/i,
];

const RATE_TOO_SMALL = /request too large for .{0,200}\bon tokens per (min(?:ute)?|day)\b/i;
const THROTTLE_WORDING = /rate.?limit|too many requests|please (?:wait|try again later)|per (?:minute|second|day)\b|\b[TR]PM\b|throttl/i;
const QUOTA_WORDING = /credit balance is too low|insufficient (?:balance|credits?|funds)|reached your (?:specified )?API usage limits/i;
const DAILY_QUOTA_WORDING = /quota.{0,200}(?:per[_ -]?day|PerDay)/i;

const LIMIT_WORDING = [
  /maximum context length is ([\d,]+)/i,
  /maximum number of tokens allowed \(?([\d,]+)/i,
  /> ?([\d,]+) maximum/i,
  /with ([\d,]+) maximum context/i,
  /configured limit of ([\d,]+) tokens/i,
  /supports up to ([\d,]+)/i,
  /context limit: [\d,]+ \+ [\d,]+ > ([\d,]+)/i,
  /must be <= ?([\d,]+)/i,
  /must have less than ([\d,]+) tokens/i,
  /context length of only ([\d,]+) tokens/i,
  /\bLimit:? ([\d,]+), Requested\b/i,
];

const REQUESTED_WORDING = [
  /input token count \(([\d,]+)\)/i,
  /input token count is ([\d,]+)/i,
  /context limit: ([\d,]+) \+/i,
  /\(([\d,]+) in the messages/i,
  /resulted in ([\d,]+) tokens/i,
  /too long: ([\d,]+) tokens/i,
  /prompt contains ([\d,]+) tokens/i,
  /requested (?:about )?([\d,]+) tokens/i,
  /your request has ([\d,]+) input tokens/i,
  /\bGiven: ([\d,]+)/i,
  /\bRequested:? ([\d,]+)/i,
];

function firstNumber(message: string, patterns: RegExp[]): number | undefined {
  for (const pattern of patterns) {
    const found = pattern.exec(message)?.[1];
    if (!found) continue;
    const value = Number(found.replace(/,/g, ""));
    if (Number.isFinite(value) && value > 0) return value;
  }
  return undefined;
}

function overflowOf(message: string): ModelErrorClass {
  const limitTokens = firstNumber(message, LIMIT_WORDING);
  const requestedTokens = firstNumber(message, REQUESTED_WORDING);
  return {
    kind: "context_overflow",
    ...(limitTokens ? { limitTokens } : {}),
    ...(requestedTokens ? { requestedTokens } : {}),
  };
}

/** Classifies an HTTP status and provider error message into a `ModelErrorKind`. */
export function classifyModelError(
  status: number,
  message: string,
  signals: { code?: string | undefined } = {},
): ModelErrorClass {
  const { code } = signals;
  if (status === 0) return { kind: "unreachable" };
  if (code === "insufficient_quota" || status === 402 || (status === 429 && DAILY_QUOTA_WORDING.test(message))) {
    return { kind: "quota" };
  }
  if (status < 500 && QUOTA_WORDING.test(message)) return { kind: "quota" };
  if ((status === 429 || status === 413) && RATE_TOO_SMALL.test(message)) return overflowOf(message);

  const named = status === 413 || code === "context_length_exceeded" || code === "request_too_large";
  const worded = !THROTTLE_WORDING.test(message) && OVERFLOW_WORDING.some((pattern) => pattern.test(message));
  if (status !== 429 && status < 500 && (named || worded)) return overflowOf(message);

  if (status === 429) return { kind: "rate_limit" };
  if (status === 408) return { kind: "timeout" };
  if (status >= 500) return { kind: "server" };
  if (status === 401 || status === 403) return { kind: "auth" };
  return { kind: "invalid" };
}

/** Structured provider request error used by model adapters and handled by the harness loop. */
export class ModelRequestError extends Error {
  readonly status: number;
  readonly retryAfterMs?: number;
  readonly kind: ModelErrorKind;
  readonly limitTokens?: number;
  readonly requestedTokens?: number;

  constructor(
    message: string,
    status: number,
    options: {
      retryAfterMs?: number;
      cause?: unknown;
      kind?: ModelErrorKind;
      code?: string | undefined;
    } = {},
  ) {
    super(message, options.cause === undefined ? undefined : { cause: options.cause });
    this.name = "ModelRequestError";
    this.status = status;
    if (options.retryAfterMs !== undefined) this.retryAfterMs = options.retryAfterMs;
    const found = classifyModelError(status, message, { code: options.code });
    this.kind = options.kind ?? found.kind;
    if (this.kind === "context_overflow") {
      if (found.limitTokens) this.limitTokens = found.limitTokens;
      if (found.requestedTokens) this.requestedTokens = found.requestedTokens;
    }
  }
}

export function modelErrorOf(
  error: unknown,
): { kind: ModelErrorKind; limitTokens?: number; requestedTokens?: number } | undefined {
  if (error === null || typeof error !== "object") return undefined;
  const candidate = error as {
    kind?: unknown;
    limitTokens?: number;
    requestedTokens?: number;
    status?: unknown;
    message?: unknown;
    code?: unknown;
  };
  if (typeof candidate.kind === "string") {
    return {
      kind: candidate.kind as ModelErrorKind,
      limitTokens: candidate.limitTokens,
      requestedTokens: candidate.requestedTokens,
    };
  }
  if (typeof candidate.status === "number" && (candidate.status === 0 || (candidate.status >= 400 && candidate.status <= 599))) {
    return classifyModelError(
      candidate.status,
      typeof candidate.message === "string" ? candidate.message : "",
      { code: typeof candidate.code === "string" ? candidate.code : undefined },
    );
  }
  const message = error instanceof Error ? error.message : typeof candidate.message === "string" ? candidate.message : "";
  if (message && !THROTTLE_WORDING.test(message) && OVERFLOW_WORDING.some((p) => p.test(message))) {
    return overflowOf(message);
  }
  return undefined;
}

/** An error whose full message is for the model (e.g. table column names), while UI logs use `eventMessage`. */
export class DocumentTextError extends Error {
  constructor(message: string, readonly eventMessage: string) {
    super(message);
    this.name = "DocumentTextError";
  }
}

export function safeErrorMessage(error: unknown): string {
  if (error instanceof DocumentTextError) return error.eventMessage;
  if (error instanceof Error) return error.message;
  return String(error);
}

/** Races `promise` against an optional `AbortSignal`. */
export async function until<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (err) => {
        signal.removeEventListener("abort", onAbort);
        reject(err);
      },
    );
  });
}

/** Retries transient model errors (rate_limit, server, timeout, unreachable) with exponential backoff. */
export async function withRetry<T>(
  fn: () => Promise<T>,
  options: { maxAttempts?: number; baseDelayMs?: number; signal?: AbortSignal } = {},
): Promise<T> {
  const maxAttempts = Math.max(1, options.maxAttempts ?? 3);
  const baseDelayMs = Math.max(50, options.baseDelayMs ?? 300);
  let lastError: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    options.signal?.throwIfAborted();
    try {
      return await fn();
    } catch (error) {
      lastError = error;
      if (options.signal?.aborted) throw error;
      const info = modelErrorOf(error);
      const retryable =
        info !== undefined &&
        (info.kind === "rate_limit" || info.kind === "server" || info.kind === "timeout" || info.kind === "unreachable");
      if (!retryable || attempt >= maxAttempts) throw error;
      const retryAfter = (error as { retryAfterMs?: number } | null)?.retryAfterMs;
      const delayMs =
        typeof retryAfter === "number" && Number.isFinite(retryAfter) && retryAfter > 0
          ? Math.min(10_000, retryAfter)
          : Math.min(5_000, baseDelayMs * 2 ** (attempt - 1));
      await new Promise<void>((resolve, reject) => {
        const timer = setTimeout(resolve, delayMs);
        options.signal?.addEventListener(
          "abort",
          () => {
            clearTimeout(timer);
            reject(options.signal?.reason ?? new DOMException("Aborted", "AbortError"));
          },
          { once: true },
        );
      });
    }
  }
  throw lastError;
}
