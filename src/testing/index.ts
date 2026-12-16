// keyhole-harness/testing: fake models for tests. scriptedModel answers from a fixed queue; fakeModel
// (fake-model.ts) is made from behavior switches that reproduce how real models fail.
// Imports only the core: no document code, no test framework, nothing from Node.
import type {
  GenerateText,
  GenerateTextUsage,
  ModelAdapter,
  ModelCapabilities,
  ModelReply,
  ModelRequest,
  SendHooks,
} from "../core/types.js";

export {
  fakeBehaviors,
  fakeModel,
  type FakeBehavior,
  type FakeModelOptions,
  type FakePlan,
} from "./fake-model.js";

/**
 * One scripted answer to `send`. The reply fields are returned as given; `text` defaults to the
 * joined `streamText`, `calls` to none. `streamThinking`, then `streamText`, go through the hooks
 * first. `throw` is thrown after that streaming, in place of a reply: give such an error a `kind`
 * (or a status) and a `retryAfterMs`, so that retries do not wait.
 */
export type ScriptedReply = Partial<ModelReply> & {
  streamText?: string[];
  streamThinking?: string[];
  throw?: unknown;
};

/** A reply, or a function that makes one from the live request and hooks (to abort, to look). */
export type ScriptedStep =
  | ScriptedReply
  | ((request: ModelRequest, hooks: SendHooks | undefined, index: number) => ScriptedReply | Promise<ScriptedReply>);

/** One scripted answer to `generateText`, when more than the text is wanted. */
export type ScriptedText = { text?: string; usage?: GenerateTextUsage; truncated?: boolean; throw?: unknown };

/** One call of `send`, recorded when it was made. */
export type RecordedSend = {
  /** Deep copy of the request as it was at the call. */
  request: ModelRequest;
  /** `Object.keys(request)`: also names the keys whose value is undefined. */
  keys: string[];
  /** typeof of every key of the hooks object, in its order. `signal: "object"` is a given signal. */
  hooks: Record<string, string>;
  /** Whether `send` was called as a method of the model. */
  onModel: boolean;
};

/** One call of `generateText`, recorded the same way. */
export type RecordedGenerate = {
  /** Copy of the data fields of the request. */
  request: { system: string; prompt: string; maxOutputTokens: number };
  /** `Object.keys(request)`. */
  keys: string[];
  /** typeof of every other key of the request (signal, onTruncated, onUsage), in its order. */
  hooks: Record<string, string>;
  /** Whether `generateText` was called as a method of the model. */
  onModel: boolean;
};

export type ScriptedModelOptions = {
  id?: string;
  name?: string;
  /** Defaults to `{ contextTokens: 8192, supportsTools: true }`. */
  capabilities?: ModelCapabilities;
  /**
   * Gives the model a `generateText` that answers with this function's text. A `ScriptedText`
   * reports `usage` through `onUsage`, then calls `onTruncated` if `truncated`, then throws `throw`.
   */
  generateText?: (
    request: Parameters<GenerateText>[0],
    index: number,
  ) => string | ScriptedText | Promise<string | ScriptedText>;
  /** Called with each record when it is made, before the reply: for one ordered log of a test. */
  onSend?: (record: RecordedSend) => void;
  onGenerateText?: (record: RecordedGenerate) => void;
};

const DATA_KEYS = ["system", "prompt", "maxOutputTokens"];

const typesOf = (value: object, skip: readonly string[] = []): Record<string, string> =>
  Object.fromEntries(
    Object.entries(value)
      .filter(([key]) => !skip.includes(key))
      .map(([key, item]) => [key, typeof item]),
  );

/**
 * A `ModelAdapter` that answers `send` from `script`, one step per call, and records every call.
 * A call beyond the end of the script throws a plain Error.
 */
export function scriptedModel(
  script: readonly ScriptedStep[],
  options: ScriptedModelOptions = {},
): {
  model: ModelAdapter;
  requests: RecordedSend[];
  generateCalls: RecordedGenerate[];
  /** How many scripted replies were not asked for. */
  left(): number;
} {
  const queue = [...script];
  const requests: RecordedSend[] = [];
  const generateCalls: RecordedGenerate[] = [];

  const model: ModelAdapter = {
    id: options.id ?? "scripted",
    ...(options.name !== undefined ? { name: options.name } : {}),
    capabilities: options.capabilities ?? { contextTokens: 8_192, supportsTools: true },
    async send(request, hooks) {
      const index = requests.length;
      const record: RecordedSend = {
        request: structuredClone(request),
        keys: Object.keys(request),
        hooks: typesOf(hooks ?? {}),
        onModel: this === model,
      };
      requests.push(record);
      options.onSend?.(record);

      const next = queue.shift();
      if (next === undefined) throw new Error(`scriptedModel: no reply left for request ${index + 1}`);
      const step = typeof next === "function" ? await next(request, hooks, index) : next;
      const { streamText, streamThinking, throw: error, ...reply } = step;
      for (const piece of streamThinking ?? []) hooks?.onThinking?.(piece);
      for (const piece of streamText ?? []) hooks?.onText?.(piece);
      if (error !== undefined) throw error;
      return { text: (streamText ?? []).join(""), calls: [], ...reply };
    },
  };

  const answer = options.generateText;
  if (answer) {
    model.generateText = async function (this: unknown, request) {
      const index = generateCalls.length;
      const record: RecordedGenerate = {
        request: {
          system: request.system,
          prompt: request.prompt,
          maxOutputTokens: request.maxOutputTokens,
        },
        keys: Object.keys(request),
        hooks: typesOf(request, DATA_KEYS),
        onModel: this === model,
      };
      generateCalls.push(record);
      options.onGenerateText?.(record);

      const out = await answer(request, index);
      if (typeof out === "string") return out;
      if (out.usage) request.onUsage?.(out.usage);
      if (out.truncated) request.onTruncated?.();
      if (out.throw !== undefined) throw out.throw;
      return out.text ?? "";
    };
  }

  return { model, requests, generateCalls, left: () => queue.length };
}
