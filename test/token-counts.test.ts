// A request's size in tokens, as the loop counts it: the estimate of a text against the tokenizers of
// four models that run in the browser (the samples and their real counts are in
// fixtures/token-counts.json), what the chat format adds to the text, and the token scale, which a
// question starts from and the replies' counts of their requests correct.
import { describe, expect, it } from "vitest";
import { createOpenAiAdapter } from "../src/adapters/openai.js";
import { createWebLlmAdapter, type WebLlmEngineLike } from "../src/adapters/webllm.js";
import {
  ESTIMATE_ERROR_SHARE,
  REPLY_TOKENS,
  calibratedTokenScale,
  estimateMessageTokens,
  estimateSystemTokens,
  toInitialMessages,
} from "../src/core/harness.js";
import { estimateTokens } from "../src/core/tokens.js";
import type {
  BudgetSnapshot,
  ChatMessage,
  HarnessConfig,
  LoopEvent,
  ModelCapabilities,
  ModelRequest,
  ToolCall,
  ToolDeclaration,
  ToolResult,
} from "../src/core/types.js";
import { askWithHarness, createHarness, MemoryDocumentStore } from "../src/index.js";
import { scriptedModel, type ScriptedStep } from "../src/testing/index.js";
import fixture from "./fixtures/token-counts.json" with { type: "json" };

type Tokenizer = keyof typeof fixture.tokenizers;
const TOKENIZERS = Object.keys(fixture.tokenizers) as Tokenizer[];
/** Text in another language or script than English, where the estimate is further off. */
const otherLanguage = (kind: string) => kind.startsWith("language: ") || kind === "arabic" || kind === "hebrew with english";
const english = fixture.samples.filter((sample) => !otherLanguage(sample.kind));
const others = fixture.samples.filter((sample) => otherLanguage(sample.kind));

/** A loop with its system text and notes. */
const harness = (config: Omit<HarnessConfig, "system" | "notes">) =>
  createHarness({
    system: "Be brief.",
    notes: {
      finalAnswer: "Stop calling tools and answer.",
      emptyReply: "Your reply was empty.",
      malformedCall: "Your tool call was malformed.",
      noAnswerText: "Write your answer as text.",
    },
    ...config,
  });

/** The estimate over the tokenizer's count. */
const ratio = (text: string, count: number) => estimateTokens(text) / count;

describe("the token estimate, against the tokenizers of four models", () => {
  it("is from 12% under to 25% over each count, on English text, code and data", () => {
    expect(english.length).toBeGreaterThanOrEqual(20);
    for (const sample of english) {
      for (const tokenizer of TOKENIZERS) {
        const label = `${sample.kind} (${sample.source}), ${tokenizer}`;
        expect(ratio(sample.text, sample.tokens[tokenizer]), label).toBeGreaterThanOrEqual(0.88);
        expect(ratio(sample.text, sample.tokens[tokenizer]), label).toBeLessThanOrEqual(1.25);
      }
    }
  });

  it("is about right for the Gemma tokenizers on all of them together, and a little over for Qwen's", () => {
    const estimate = english.reduce((sum, sample) => sum + estimateTokens(sample.text), 0);
    const together = Object.fromEntries(
      TOKENIZERS.map((tokenizer) => {
        const real = english.reduce((sum, sample) => sum + sample.tokens[tokenizer], 0);
        return [tokenizer, Math.round((estimate / real) * 100) / 100];
      }),
    );
    // A change to the estimator shows here first. Before the weights were checked against these
    // counts, the estimate was 1.11, 1.14, 1.06 and 1.06 of them.
    expect(together).toEqual({ "qwen3.5": 1.05, "qwen2.5": 1.08, gemma3: 1, gemma2: 1 });
  });

  it("is under a count by at most ESTIMATE_ERROR_SHARE of itself, on English texts of 600 characters or more", () => {
    // The pre-send guard keeps that much room for the miss, so that the answer keeps its own. The
    // largest miss is a JSON tool result on Gemma 2: 679 tokens where the estimate is 631, 7.6% of it.
    const large = english.filter((sample) => sample.text.length >= 600);
    expect(large.length).toBeGreaterThanOrEqual(15);
    let largest = 0;
    for (const sample of large) {
      const estimate = estimateTokens(sample.text);
      for (const tokenizer of TOKENIZERS) {
        const miss = (sample.tokens[tokenizer] - estimate) / estimate;
        expect(miss, `${sample.kind} (${sample.source}), ${tokenizer}`).toBeLessThanOrEqual(ESTIMATE_ERROR_SHARE);
        largest = Math.max(largest, miss);
      }
    }
    // And the room is not much more than the largest miss.
    expect(largest).toBeGreaterThan(ESTIMATE_ERROR_SHARE - 0.01);
  });

  it("is from 25% under to 80% over each count in other languages and scripts", () => {
    // German on Qwen 2.5 is the furthest under (0.76); Russian is the furthest over (1.78 on Qwen 3.5),
    // and Chinese and Japanese are over on most: the script weights count those too high.
    expect(others.length).toBeGreaterThanOrEqual(7);
    for (const sample of others) {
      for (const tokenizer of TOKENIZERS) {
        const label = `${sample.kind}, ${tokenizer}`;
        expect(ratio(sample.text, sample.tokens[tokenizer]), label).toBeGreaterThanOrEqual(0.75);
        expect(ratio(sample.text, sample.tokens[tokenizer]), label).toBeLessThanOrEqual(1.8);
      }
    }
  });
});

describe("what the chat format adds", () => {
  it("to a message: 5 tokens for its role's markers, and one for the blank line between two parts", () => {
    expect(estimateMessageTokens({ role: "user", parts: [{ text: "How many pens?" }] })).toBe(estimateTokens("How many pens?") + 5);
    expect(estimateMessageTokens({ role: "user", parts: [{ text: "--- a file ---" }, { text: "How many pens?" }] })).toBe(
      estimateTokens("--- a file ---") + estimateTokens("How many pens?") + 6,
    );
    expect(estimateMessageTokens({ role: "assistant", parts: [] })).toBe(5);
    // Without the adapter's text for them, a tool round's calls and results take 8 tokens each.
    const call = { id: "c1", name: "lookup", args: { word: "SLM" } };
    expect(estimateMessageTokens({ role: "tools", calls: [call], answers: [{ call, result: { meaning: "a model" } }] })).toBe(
      estimateTokens(`lookup${JSON.stringify(call.args)}`) + 8 + estimateTokens(JSON.stringify({ meaning: "a model" })) + 8,
    );
  });

  it("to a tool round, with the adapter's text for its calls and results: their messages' markers, and a line between two", () => {
    const capabilities: ModelCapabilities = {
      toolCallText: (call) => `<call>${call.name}</call>`,
      toolResultText: (call, result) => `<result of="${call.name}">${JSON.stringify(result)}</result>`,
    };
    const first = { id: "c1", name: "lookup", args: { word: "SLM" } };
    const second = { id: "c2", name: "define", args: { word: "LLM" } };
    const round = {
      role: "tools" as const,
      calls: [first, second],
      answers: [
        { call: first, result: { meaning: "a small model" } },
        { call: second, result: { meaning: "a large model" } },
      ],
    };
    expect(estimateMessageTokens(round, capabilities)).toBe(
      estimateTokens("<call>lookup</call>") + 5 +
        estimateTokens("<call>define</call>") + 1 +
        estimateTokens('<result of="lookup">{"meaning":"a small model"}</result>') + 5 +
        estimateTokens('<result of="define">{"meaning":"a large model"}</result>') + 1,
    );
  });

  it("with the WebLLM adapter: a tool round is counted as the request carries it", async () => {
    const bodies: Array<{ messages: Array<{ role: string; content: string }> }> = [];
    const adapter = createWebLlmAdapter({
      modelId: "gemma-2-2b-it-q4f16_1-MLC",
      engine: {
        chat: {
          completions: {
            async create(body: Record<string, unknown>) {
              bodies.push(body as (typeof bodies)[number]);
              return { choices: [{ message: { content: "ok" }, finish_reason: "stop" }] };
            },
          },
        },
      },
    });
    const first: ToolCall = { id: "c1", name: "lookup", args: { word: "SLM" } };
    const second: ToolCall = { id: "c2", name: "lookup", args: { word: "LLM" } };
    const results: ToolResult[] = [{ meaning: "a small model" }, { meaning: "a large model" }];
    await adapter.send({
      system: "",
      messages: [
        { role: "user", parts: [{ text: "SLM and LLM?" }] },
        { role: "tools", calls: [first, second], answers: [{ call: first, result: results[0]! }, { call: second, result: results[1]! }] },
      ],
    });
    const [, calls, answers] = bodies[0]!.messages;
    const { toolCallText, toolResultText } = adapter.capabilities;
    expect(calls).toEqual({ role: "assistant", content: [first, second].map((call) => toolCallText!(call)).join("\n") });
    expect(answers).toEqual({
      role: "user",
      content: [first, second].map((call, i) => toolResultText!(call, results[i]!)).join("\n"),
    });
  });

  it("to a request's tool rounds, with the adapter's text for them", async () => {
    const capabilities: ModelCapabilities = {
      contextTokens: 8_192,
      supportsTools: true,
      // Tags far longer than the 8 tokens the loop counts without them.
      toolCallText: (call) => `<a call to the tool, as the adapter writes it>${JSON.stringify(call.args)}</a call>`,
      toolResultText: (_call, result) => `<what the tool gave back, as the adapter writes it>${JSON.stringify(result)}</what>`,
    };
    const scripted = scriptedModel(
      [{ text: "", calls: [{ id: "c1", name: "lookup", args: { word: "SLM" } }] }, { text: "Done." }],
      { capabilities },
    );
    const result = await harness({ model: scripted.model, plugins: [glossary] }).ask(question());
    const sent = result.budgetSnapshots[1]!;
    expect(sent.activeToolsTokens).toBe(
      estimateTokens('<a call to the tool, as the adapter writes it>{"word":"SLM"}</a call>') + 5 +
        estimateTokens('<what the tool gave back, as the adapter writes it>{"meaning":"a small language model"}</what>') + 5,
    );
  });

  it("to the system text: 5 tokens, and nothing when there is no text", () => {
    expect(estimateSystemTokens("")).toBe(0);
    expect(estimateSystemTokens("Be brief.")).toBe(estimateTokens("Be brief.") + 5);
  });

  it("to a request: the opening of the reply, counted in historyTokens", async () => {
    const scripted = scriptedModel([{ text: "Hi." }]);
    const result = await harness({ model: scripted.model }).ask({
      messages: [{ role: "user", text: "Hello there" }],
    });
    const request = scripted.requests[0]!.request;
    const snapshot = result.budgetSnapshots[0]!;
    expect(snapshot.systemTokens).toBe(estimateSystemTokens(request.system));
    expect(snapshot.historyTokens).toBe(estimateTokens("Hello there") + 5 + REPLY_TOKENS);
    expect(snapshot.totalSentTokens).toBe(snapshot.systemTokens + snapshot.historyTokens);
  });

  it("with the OpenAI-compatible adapter: the tool list is counted as the body carries it", async () => {
    const lookup: ToolDeclaration = {
      name: "lookup",
      description: "Looks up a word in the glossary.",
      parameters: { type: "object", properties: { word: { type: "string" } }, required: ["word"] },
    };
    const bodies: Array<{ tools?: unknown }> = [];
    const adapter = createOpenAiAdapter({
      baseUrl: "http://model.invalid/v1",
      model: "m",
      stream: false,
      fetch: (async (_url: unknown, init?: RequestInit) => {
        bodies.push(JSON.parse(String(init?.body)) as { tools?: unknown });
        return new Response(JSON.stringify({ choices: [{ message: { content: "ok" }, finish_reason: "stop" }] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }) as typeof fetch,
    });
    const request: ModelRequest = { system: "", messages: [{ role: "user", parts: [{ text: "SLM?" }] }], tools: [lookup], toolChoice: "auto" };
    await adapter.send(request);
    expect(adapter.capabilities.toolListText?.([lookup], "auto")).toBe(JSON.stringify(bodies[0]!.tools));
    expect(adapter.capabilities.toolListText?.([lookup], "none")).toBe(JSON.stringify(bodies[0]!.tools));
  });
});

/**
 * A model whose replies count their request: `counts[i]` makes the count from the loop's estimate of
 * the request before the scale. Each reply but the last calls the tool. `observed` keeps each count
 * over that estimate.
 */
function countingModel(counts: ReadonlyArray<(estimate: number) => number>) {
  let latest: BudgetSnapshot | undefined;
  const observed: number[] = [];
  const replies: ScriptedStep[] = counts.map((count, index) => () => {
    const estimate = latest!.totalSentTokens / latest!.tokenScale;
    const inputTokens = count(estimate);
    observed.push(inputTokens / estimate);
    const last = index === counts.length - 1;
    return { text: last ? "Done." : "", calls: last ? [] : [{ id: `c${index}`, name: "lookup", args: { word: "SLM" } }], usage: { inputTokens } };
  });
  const scripted = scriptedModel(replies, { capabilities: { contextTokens: 8_192, supportsTools: true } });
  const onEvent = (event: unknown) => {
    if ((event as LoopEvent).type === "token_budget") latest = (event as Extract<LoopEvent, { type: "token_budget" }>).snapshot;
  };
  return { ...scripted, onEvent, observed };
}

/** `factor` times the estimate, to the nearest token. */
const times = (factor: number) => (estimate: number) => Math.round(estimate * factor);
/** The scale after a counted reply: 30% of the way to the count over the estimate, to 3 decimals. */
const next = (scale: number, observed: number) => Math.round((0.7 * scale + 0.3 * observed) * 1000) / 1000;

const glossary = {
  name: "glossary",
  start: () => ({
    tools: [
      {
        declaration: {
          name: "lookup",
          description: "Looks up a word in the glossary.",
          parameters: { type: "object", properties: { word: { type: "string" } }, required: ["word"] },
        } satisfies ToolDeclaration,
        execute: async () => ({ meaning: "a small language model" }),
      },
    ],
  }),
};

const question = (onEvent?: (event: unknown) => void) => ({ messages: [{ role: "user" as const, text: "What is an SLM?" }], onEvent });

describe("the token scale", () => {
  it("starts from tokenScale, else the adapter's own, else 1", async () => {
    for (const [given, own, expected] of [
      [0.8, 1.3, 0.8],
      [undefined, 1.3, 1.3],
      [undefined, undefined, 1],
    ] as const) {
      const scripted = scriptedModel([{ text: "Hi." }], { capabilities: { contextTokens: 8_192, ...(own ? { tokenScale: own } : {}) } });
      const result = await harness({ model: scripted.model, ...(given ? { tokenScale: given } : {}) }).ask(question());
      const snapshot = result.budgetSnapshots[0]!;
      expect(snapshot.tokenScale, String(given)).toBe(expected);
      expect(snapshot.systemTokens).toBe(Math.ceil(estimateSystemTokens(scripted.requests[0]!.request.system) * expected));
      // No reply counted its request: the scale is where it started.
      expect(result.tokenScale).toBe(expected);
    }
  });

  it("learns from each reply's count of its request, and the next question goes on from it", async () => {
    // Each reply counts its request at about 0.8 of the estimate: the scale goes 1, 0.94, 0.898.
    const first = countingModel([times(0.8), times(0.8)]);
    const one = await harness({ model: first.model, plugins: [glossary] }).ask(question(first.onEvent));
    const [a, b] = first.observed as [number, number];
    expect(a).toBeCloseTo(0.8, 1);
    expect(one.budgetSnapshots.map((snapshot) => snapshot.tokenScale)).toEqual([1, next(1, a)]);
    expect(one.tokenScale).toBe(next(next(1, a), b));
    expect(one.tokenScale).toBeCloseTo(0.898, 2);

    const second = countingModel([times(0.8)]);
    const two = await harness({ model: second.model, plugins: [glossary], tokenScale: one.tokenScale }).ask(question(second.onEvent));
    expect(two.budgetSnapshots[0]!.tokenScale).toBe(one.tokenScale);
    expect(two.tokenScale).toBe(next(one.tokenScale, second.observed[0]!));
  });

  it("leaves out a count under half or over two and a half times the estimate: not the whole request", async () => {
    // A server that reused a cached prompt counts only the tokens it read anew.
    for (const factor of [0.4, 2.6]) {
      const scripted = countingModel([times(factor), times(1.2)]);
      const result = await harness({ model: scripted.model, plugins: [glossary] }).ask(question(scripted.onEvent));
      expect(result.budgetSnapshots.map((snapshot) => snapshot.tokenScale), String(factor)).toEqual([1, 1]);
      expect(result.tokenScale).toBe(next(1, scripted.observed[1]!));
    }
  });

  it("takes a count from half to two and a half times the estimate before the scale, edges included", () => {
    expect(calibratedTokenScale(1, 100, 50)).toBe(0.85);
    expect(calibratedTokenScale(1, 100, 250)).toBe(1.45);
    expect(calibratedTokenScale(1, 100, 49)).toBe(1);
    expect(calibratedTokenScale(1, 100, 251)).toBe(1);
    // The estimate given is after the scale: at a scale of 2, an estimate of 200 is 100 before it.
    expect(calibratedTokenScale(2, 200, 50)).toBe(1.55);
    expect(calibratedTokenScale(2, 200, 49)).toBe(2);
    // No count, or nothing to set it against: the scale stays.
    expect(calibratedTokenScale(1.2, 100, undefined)).toBe(1.2);
    expect(calibratedTokenScale(1.2, 0, 80)).toBe(1.2);
  });

  it("brings a tokenScale outside 0.5 to 2.5, which no count can teach, inside it", async () => {
    for (const [given, expected] of [
      [0.05, 0.5],
      [105, 2.5],
    ] as const) {
      const scripted = scriptedModel([{ text: "Hi." }]);
      const result = await harness({ model: scripted.model, tokenScale: given }).ask(question());
      expect(result.budgetSnapshots[0]!.tokenScale, String(given)).toBe(expected);
    }
  });

  it("refuses a tokenScale that is not a positive finite number", async () => {
    for (const bad of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, "1"]) {
      const scripted = scriptedModel([{ text: "never" }]);
      await expect(harness({ model: scripted.model, tokenScale: bad as number }).ask(question())).rejects.toThrow(
        `tokenScale must be a positive finite number, got ${String(bad)}.`,
      );
      expect(scripted.requests).toEqual([]);
    }
  });

  it("is passed on by askWithHarness, with the harness and without it", async () => {
    const store = new MemoryDocumentStore();
    const messages = [{ role: "user" as const, text: "Hello" }];
    for (const bypassHarness of [false, true]) {
      const scripted = scriptedModel([{ text: "Hi." }]);
      const result = await askWithHarness({ store, model: scripted.model, documentIds: [], messages, tokenScale: 0.9, bypassHarness });
      expect(result.budgetSnapshots[0]!.tokenScale, String(bypassHarness)).toBe(0.9);
      expect(result.tokenScale).toBe(0.9);
    }
    const refused = scriptedModel([{ text: "never" }]);
    await expect(askWithHarness({ store, model: refused.model, documentIds: [], messages, tokenScale: -2, bypassHarness: true })).rejects.toThrow(
      /tokenScale/,
    );
  });

  it("starts at 1 with WebLLM: the adapter claims no scale of its own", () => {
    const adapter = createWebLlmAdapter({ engine: {} as never });
    expect(adapter.capabilities.tokenScale).toBeUndefined();
  });
});

describe("WebLLM's count of a request", () => {
  const GEMMA = "gemma-2-2b-it-q4f16_1-MLC";
  type Reply = { content: string; finish?: string; prompt: number; completion: number };
  /** An engine that answers each request with the next reply, streamed when asked, as WebLLM does:
   *  its usage counts the prompt tokens it read for the request. */
  const engineOf = (replies: Reply[]): WebLlmEngineLike => ({
    chat: {
      completions: {
        async create(body: Record<string, unknown>) {
          const reply = replies.shift()!;
          const usage = { prompt_tokens: reply.prompt, completion_tokens: reply.completion };
          const finish_reason = reply.finish ?? "stop";
          if (!body.stream) return { choices: [{ message: { content: reply.content }, finish_reason }], usage };
          async function* stream() {
            const half = Math.ceil(reply.content.length / 2);
            yield { choices: [{ delta: { content: reply.content.slice(0, half) }, finish_reason: null }] };
            yield { choices: [{ delta: { content: reply.content.slice(half) }, finish_reason }] };
            yield { choices: [], usage };
          }
          return stream();
        },
      },
    },
  });
  /** A chat of user and assistant turns, in turn. */
  const chat = (...texts: string[]): ModelRequest => ({
    system: "Be brief.",
    messages: texts.map((text, i) => ({ role: i % 2 === 0 ? ("user" as const) : ("assistant" as const), parts: [{ text }] })),
  });

  it("is the whole request when WebLLM goes on from the conversation it holds, with the part it kept as cached", async () => {
    // WebLLM keeps a conversation's tokens, its reply's too, and reads only what a request adds to it.
    const adapter = createWebLlmAdapter({
      modelId: GEMMA,
      engine: engineOf([
        { content: "Hello!", prompt: 40, completion: 3 },
        { content: "Sure.", prompt: 12, completion: 2 },
        { content: "Bye.", prompt: 9, completion: 2 },
      ]),
    });
    expect((await adapter.send(chat("Hi"))).usage).toEqual({ inputTokens: 40, outputTokens: 3 });
    const streamed = await adapter.send(chat("Hi", "Hello!", "Help me?"), { onText: () => {} });
    expect(streamed.usage).toEqual({ inputTokens: 40 + 3 + 12, cachedInputTokens: 43, outputTokens: 2 });
    const third = await adapter.send(chat("Hi", "Hello!", "Help me?", "Sure.", "Thanks."));
    expect(third.usage).toEqual({ inputTokens: 55 + 2 + 9, cachedInputTokens: 57, outputTokens: 2 });
  });

  it("is WebLLM's own count when it reads the request whole", async () => {
    /** The second request's usage, after a first reply and anything done in between. */
    const second = async (
      first: Reply,
      next: ModelRequest,
      options: { modelId?: string; between?: (adapter: ReturnType<typeof createWebLlmAdapter>) => Promise<unknown> } = {},
    ) => {
      const adapter = createWebLlmAdapter({
        modelId: options.modelId ?? GEMMA,
        engine: engineOf([
          first,
          ...(options.between ? [{ content: "No.", prompt: 20, completion: 1 }] : []),
          { content: "Sure.", prompt: 60, completion: 2 },
        ]),
      });
      await adapter.send(chat("Hi"));
      if (options.between) await options.between(adapter);
      return (await adapter.send(next)).usage;
    };
    const whole = { inputTokens: 60, outputTokens: 2 };
    const hello: Reply = { content: "Hello!", prompt: 40, completion: 3 };
    // Another conversation.
    expect(await second(hello, chat("Hi", "Hey!", "Help me?"))).toEqual(whole);
    expect(await second(hello, chat("Help me?"))).toEqual(whole);
    // A reply cut short, which WebLLM does not go on from.
    expect(await second({ ...hello, finish: "length" }, chat("Hi", "Hello!", "Help me?"))).toEqual(whole);
    // A reply with blank space around it: the next request carries it trimmed, so WebLLM's differs.
    expect(await second({ ...hello, content: " Hello!\n" }, chat("Hi", "Hello!", "Help me?"))).toEqual(whole);
    // A model that thought: WebLLM keeps the thinking with the reply.
    const thought: Reply = { content: "A greeting.</think>\n\nHello!", prompt: 40, completion: 9 };
    expect(await second(thought, chat("Hi", "Hello!", "Help me?"), { modelId: "Qwen3.5-0.8B-q4f16_1-MLC" })).toEqual(whole);
    // Text generated in between replaces the conversation.
    const between = (adapter: ReturnType<typeof createWebLlmAdapter>) => adapter.generateText!({ system: "", prompt: "Search?", maxOutputTokens: 8 });
    expect(await second(hello, chat("Hi", "Hello!", "Help me?"), { between })).toEqual(whole);
  });
});

describe("the bypass path's count of a request", () => {
  it("counts the chat's tool rounds, as the loop does", async () => {
    const call = { id: "c1", name: "read_document", args: { documentId: "log", lines: "1-3" } };
    const messages: ChatMessage[] = [
      { role: "user", text: "What does the log say?" },
      { role: "tools", calls: [{ ...call, result: { text: "L1 ok\nL2 ok\nL3 failed" } }] },
      { role: "assistant", text: "One line failed." },
      { role: "user", text: "Which one?" },
    ];
    const scripted = scriptedModel([{ text: "L3." }]);
    const store = new MemoryDocumentStore();
    const result = await askWithHarness({ store, model: scripted.model, documentIds: [], messages, bypassHarness: true });
    const snapshot = result.budgetSnapshots[0]!;
    expect(snapshot.activeToolsTokens).toBe(estimateMessageTokens(toInitialMessages(messages)[1]!));
    expect(snapshot.totalSentTokens).toBe(snapshot.systemTokens + snapshot.historyTokens + snapshot.activeToolsTokens);
  });
});
