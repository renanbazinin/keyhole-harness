// Roadmap step 1: a thinking budget, then an answer. The loop sizes each request's output room,
// gives thinking its share, stops thinking that spends its budget or repeats itself, then sends the
// same request again with thinking off. A reply whose text repeats itself is stopped and cut.
// The fakes below stream as real adapters do and misbehave on purpose.
import { describe, expect, it } from "vitest";
import { createOpenAiAdapter } from "../src/adapters/openai.js";
import { REPLY_TOKENS, estimateMessageTokens, estimateSystemTokens } from "../src/core/harness.js";
import {
  askWithHarness,
  createHarness,
  estimateTokens,
  ingestDocument,
  MemoryDocumentStore,
  ModelRequestError,
  type HarnessConfig,
  type LoopEvent,
  type ModelAdapter,
  type ModelCapabilities,
  type ModelMessage,
  type ModelReply,
  type ModelRequest,
  type Plugin,
  type PluginEvent,
  type SendHooks,
  type ToolDeclaration,
} from "../src/index.js";
import { scriptedModel, type ScriptedStep } from "../src/testing/index.js";

const notes = {
  finalAnswer: "Stop calling tools and answer.",
  emptyReply: "Your reply was empty.",
  malformedCall: "Your tool call was malformed.",
  noAnswerText: "Write your answer as text.",
};

const lookup: ToolDeclaration = {
  name: "lookup",
  description: "Looks up a word in the glossary.",
  parameters: { type: "object", properties: { word: { type: "string" } }, required: ["word"] },
};

/** One tool, so that the loop has a tools phase. */
const glossary: Plugin = {
  name: "glossary",
  start: () => ({
    tools: [{ declaration: lookup, execute: async (args) => ({ meaning: `${String(args.word)}: a small language model` }) }],
  }),
};

type Event = LoopEvent | PluginEvent;
type Script = (request: ModelRequest, hooks: SendHooks, index: number) => Promise<ModelReply>;

/**
 * A model that answers each request with `script`, and keeps a deep copy of every request. By default
 * its adapter switches thinking off, as WebLLM's does.
 */
function streamingModel(
  script: Script,
  capabilities: ModelCapabilities = { contextTokens: 8_192, supportsTools: true, switchesThinkingOff: true },
): { model: ModelAdapter; requests: ModelRequest[] } {
  const requests: ModelRequest[] = [];
  const model: ModelAdapter = {
    id: "streaming-fake",
    capabilities,
    async send(request, hooks = {}) {
      requests.push(structuredClone(request));
      return script(request, hooks, requests.length - 1);
    },
  };
  return { model, requests };
}

/**
 * Sends each piece through `emit`, a microtask apart, and returns them joined. Once the signal is
 * aborted it throws the signal's reason, as the adapters do; with `ignoreAbort` it streams on.
 */
async function stream(
  pieces: Iterable<string>,
  emit: ((piece: string) => void) | undefined,
  signal: AbortSignal | undefined,
  ignoreAbort = false,
): Promise<string> {
  let all = "";
  for (const piece of pieces) {
    await Promise.resolve();
    if (signal?.aborted && !ignoreAbort) throw signal.reason;
    emit?.(piece);
    all += piece;
  }
  return all;
}

/** Thinking that never closes and never repeats itself. */
function* endlessThoughts(): Generator<string> {
  for (let i = 1; i <= 20_000; i++) yield `Thought ${i}: item ${(i * 37) % 1000} is checked against rule ${i % 11}. `;
  throw new Error("The thinking was never stopped.");
}

/** The same piece, again and again. */
function* again(piece: string): Generator<string> {
  for (let i = 0; i < 20_000; i++) yield piece;
  throw new Error("The loop was never stopped.");
}

function* chain(...parts: Iterable<string>[]): Generator<string> {
  for (const part of parts) yield* part;
}

function* take(source: Iterable<string>, count: number): Generator<string> {
  let taken = 0;
  for (const piece of source) {
    if (taken++ >= count) return;
    yield piece;
  }
}

/** Streams `text` as the answer and returns it. */
async function answer(text: string, hooks: SendHooks): Promise<ModelReply> {
  await stream([text], hooks.onText, hooks.signal);
  return { text, calls: [], finish: "complete", finishReason: "stop" };
}

/**
 * Thinks without end until the request's output limit, as a real model whose thinking nothing stops:
 * the reply is cut there, with no text.
 */
async function thinkUntilLimit(request: ModelRequest, hooks: SendHooks): Promise<ModelReply> {
  const limit = request.maxOutputTokens ?? Number.POSITIVE_INFINITY;
  let thinking = "";
  for (const piece of endlessThoughts()) {
    if (estimateTokens(thinking + piece) > limit) break;
    await stream([piece], hooks.onThinking, hooks.signal);
    thinking += piece;
  }
  return { text: "", thinking, calls: [], finish: "cut", finishReason: "length" };
}

/** Thinks for `count` thoughts, then streams `text` as the answer. */
async function thinkThenAnswer(count: number, text: string, hooks: SendHooks): Promise<ModelReply> {
  const thinking = await stream(take(endlessThoughts(), count), hooks.onThinking, hooks.signal);
  await stream([text], hooks.onText, hooks.signal);
  return { text, thinking, calls: [], finish: "complete", finishReason: "stop" };
}

/** Asks one question and keeps every event. */
async function ask(config: Omit<HarnessConfig, "notes" | "system"> & { system?: string }, text = "What is an SLM?") {
  const events: Event[] = [];
  const streamed: string[] = [];
  const result = await createHarness({ system: "You answer questions.", notes, ...config }).ask({
    messages: [{ role: "user", text }],
    onEvent: (event) => events.push(event),
    onText: (delta) => streamed.push(delta),
  });
  return { result, events, streamed };
}

const ofType = <T extends Event["type"]>(events: readonly Event[], type: T) =>
  events.filter((event): event is Extract<LoopEvent, { type: T }> => event.type === type);

/** The event types without the streamed deltas. */
const outline = (events: readonly Event[]) =>
  events.map((event) => event.type).filter((type) => type !== "thinking_delta" && type !== "text_delta");

describe("a thinking budget, then an answer", () => {
  it("stops thinking that never ends at its budget, sends the same request with thinking off, and answers", async () => {
    const { model, requests } = streamingModel(async (request, hooks) => {
      if (request.thinking === "off") return answer("An SLM is a small language model.", hooks);
      await stream(endlessThoughts(), hooks.onThinking, hooks.signal);
      throw new Error("not reached");
    });
    const { result, events } = await ask({ model, plugins: [glossary], contextTokens: 2_048 });

    // The answer step is the same request with thinking off: messages, tools, tool choice, output room.
    expect(requests).toHaveLength(2);
    expect(requests[0]?.thinking).toBeUndefined();
    expect(requests[0]?.toolChoice).toBe("auto");
    expect(requests[1]).toEqual({ ...requests[0], thinking: "off" });

    const [first, second] = result.budgetSnapshots;
    const budget = first?.thinkingBudgetTokens ?? 0;
    expect(budget).toBeGreaterThanOrEqual(128);
    expect(second?.thinkingBudgetTokens).toBe(0);
    const stopped = ofType(events, "thinking_stopped");
    expect(stopped).toEqual([
      {
        type: "thinking_stopped",
        timestamp: expect.any(Number),
        turn: 1,
        reason: "budget",
        thinkingTokens: expect.any(Number),
        budgetTokens: budget,
        answerStep: true,
      },
    ]);
    // Counted as it streams: stopped by the piece that went over the budget.
    expect(stopped[0]!.thinkingTokens).toBeGreaterThan(budget);
    expect(stopped[0]!.thinkingTokens - budget).toBeLessThan(estimateTokens(endlessThoughts().next().value as string) + 2);

    expect(outline(events)).toEqual(["turn_start", "token_budget", "thinking_stopped", "token_budget", "complete"]);
    expect(result.text).toBe("An SLM is a small language model.");
    expect(result.answered).toBe(true);
    expect(result.thinking).toMatch(/^Thought 1: /);
    // The stopped request counts as a request.
    expect(result.usage.requests).toBe(2);
  });

  it("stops thinking that repeats itself, with the reason loop, before its budget", async () => {
    const { model, requests } = streamingModel(async (request, hooks) => {
      if (request.thinking === "off") return answer("An SLM is a small language model.", hooks);
      await stream(again("I should look the word up once more. "), hooks.onThinking, hooks.signal);
      throw new Error("not reached");
    });
    const { result, events } = await ask({ model, plugins: [glossary] });

    const stopped = ofType(events, "thinking_stopped");
    expect(stopped).toMatchObject([{ reason: "loop", turn: 1, answerStep: true }]);
    expect(stopped[0]!.thinkingTokens).toBeLessThan(stopped[0]!.budgetTokens);
    // The answer step, not a nudge: the same request again, with thinking off.
    expect(requests[1]).toEqual({ ...requests[0], thinking: "off" });
    expect(outline(events)).toEqual(["turn_start", "token_budget", "thinking_stopped", "token_budget", "complete"]);
    expect(result.text).toBe("An SLM is a small language model.");
    expect(result.answered).toBe(true);
  });

  it("stops an answer that repeats itself and keeps its first copy", async () => {
    const { model, requests } = streamingModel(async (_request, hooks) => {
      await stream(chain(["Intro.\n"], again("The answer is 42 because of the data. ")), hooks.onText, hooks.signal);
      throw new Error("not reached");
    });
    const { result, events, streamed } = await ask({ model }, "Why 42?");

    const kept = "Intro.\nThe answer is 42 because of the data.";
    expect(ofType(events, "answer_stopped")).toEqual([
      { type: "answer_stopped", timestamp: expect.any(Number), turn: 1, reason: "loop", keptCharacters: kept.length },
    ]);
    expect(outline(events)).toEqual(["turn_start", "token_budget", "answer_stopped", "complete"]);
    expect(requests).toHaveLength(1);
    expect(result.text).toBe(kept);
    expect(result.finishReason).toBe("loop");
    expect(result.answered).toBe(true);
    expect(streamed.join("").startsWith(kept)).toBe(true);
  });

  it("cuts a reply that repeats a tool call to one call, and the loop goes on with it", async () => {
    const call = `<tool_call>{"name":"lookup","arguments":{"word":"SLM"}}</tool_call>\n`;
    const { model } = streamingModel(async (_request, hooks, index) => {
      if (index > 0) return answer("An SLM is a small language model.", hooks);
      await stream(again(call), hooks.onText, hooks.signal);
      throw new Error("not reached");
    });
    const { result, events } = await ask({ model, plugins: [glossary] });

    expect(ofType(events, "answer_stopped")).toMatchObject([{ turn: 1, keptCharacters: call.trimEnd().length }]);
    expect(result.steps.map((step) => [step.name, step.args])).toEqual([["lookup", { word: "SLM" }]]);
    expect(result.text).toBe("An SLM is a small language model.");
  });

  it("does not stop a request that asked for no thinking for its thinking, and sends it only once", async () => {
    // The adapter says it switches thinking off, but this model thinks all the same.
    const { model, requests } = streamingModel(async (request, hooks) => {
      if (request.thinking !== "off") {
        await stream(endlessThoughts(), hooks.onThinking, hooks.signal);
        throw new Error("not reached");
      }
      return thinkUntilLimit(request, hooks);
    });
    const { result, events } = await ask({ model, contextTokens: 2_048 });

    // The request is stopped at its budget. Its answer step, and then the nudge for text, think until
    // their output limit: sent again, they would only think again.
    const budget = result.budgetSnapshots[0]?.thinkingBudgetTokens;
    expect(requests.map((request) => request.thinking)).toEqual([undefined, "off", "off"]);
    expect(ofType(events, "thinking_stopped").map((event) => [event.reason, event.budgetTokens])).toEqual([["budget", budget]]);
    expect(ofType(events, "nudge_retry").map((event) => event.reason)).toEqual(["no_text"]);
    expect(requests[2]?.messages.at(-1)).toEqual({ role: "user", parts: [{ text: notes.noAnswerText }] });
    expect(result.answered).toBe(false);
    expect(result.text).toBe("");
    expect(result.finishReason).toBe("length");
    expect(result.usage.requests).toBe(3);
  });

  it("stops a request that asked for no thinking when its thinking loops, and takes no answer step", async () => {
    const { model, requests } = streamingModel(async (request, hooks) => {
      if (request.thinking !== "off") {
        await stream(endlessThoughts(), hooks.onThinking, hooks.signal);
        throw new Error("not reached");
      }
      await stream(again("I should look the word up once more. "), hooks.onThinking, hooks.signal);
      throw new Error("not reached");
    });
    const { result, events } = await ask({ model, contextTokens: 2_048 });

    // The budget stop's answer step loops, and so does the nudge for text: each is stopped once.
    expect(requests.map((request) => request.thinking)).toEqual([undefined, "off", "off"]);
    expect(ofType(events, "thinking_stopped").map((event) => [event.reason, event.budgetTokens, event.answerStep])).toEqual([
      ["budget", result.budgetSnapshots[0]?.thinkingBudgetTokens, true],
      ["loop", 0, false],
      ["loop", 0, false],
    ]);
    expect(result.answered).toBe(false);
    expect(result.finishReason).toBe("thinking_stopped");
    expect(result.usage.requests).toBe(3);
  });

  it("does not stop thinking at its budget when the adapter cannot switch thinking off", async () => {
    // Stopped, the model would think again in the answer step: its thinking goes on to its answer.
    const { model, requests } = streamingModel(
      async (_request, hooks) => thinkThenAnswer(400, "An SLM is a small language model.", hooks),
      { contextTokens: 2_048, supportsTools: true },
    );
    const { result, events } = await ask({ model });

    // No budget applies, so the snapshot reports none. The request still asks for thinking.
    const snapshot = result.budgetSnapshots[0]!;
    expect("thinkingBudgetTokens" in snapshot).toBe(false);
    // The thinking goes past the budget that an adapter which switches thinking off would get: half
    // the output room, leaving the answer its 512 tokens.
    const output = snapshot.outputTokens!;
    const budget = Math.min(Math.floor(output / 2), output - 512);
    expect(budget).toBeGreaterThanOrEqual(128);
    expect(estimateTokens(result.thinking ?? "")).toBeGreaterThan(budget);
    expect(requests.map((request) => request.thinking)).toEqual([undefined]);
    expect(ofType(events, "thinking_stopped")).toEqual([]);
    expect(result.text).toBe("An SLM is a small language model.");
    expect(result.answered).toBe(true);
  });

  it("still stops thinking that loops when the adapter cannot switch thinking off, and takes no answer step", async () => {
    const { model, requests } = streamingModel(
      async (_request, hooks, index) => {
        if (index > 0) return thinkThenAnswer(3, "An SLM is a small language model.", hooks);
        await stream(again("I should look the word up once more. "), hooks.onThinking, hooks.signal);
        throw new Error("not reached");
      },
      { contextTokens: 8_192, supportsTools: true },
    );
    const { result, events } = await ask({ model });

    // Sent again with thinking off, the model would think again: the request ends with no text, and
    // the nudge for text follows. It asks for no thinking too; this adapter cannot switch it off, so
    // the model thinks a little, and answers.
    expect(ofType(events, "thinking_stopped")).toMatchObject([{ reason: "loop", turn: 1, answerStep: false }]);
    expect(outline(events)).toEqual(["turn_start", "token_budget", "thinking_stopped", "nudge_retry", "token_budget", "complete"]);
    expect(ofType(events, "nudge_retry").map((event) => event.reason)).toEqual(["no_text"]);
    expect(requests.map((request) => request.thinking)).toEqual([undefined, "off"]);
    expect(requests[1]?.messages.at(-1)).toEqual({ role: "user", parts: [{ text: notes.noAnswerText }] });
    expect(result.text).toBe("An SLM is a small language model.");
    expect(result.answered).toBe(true);
  });

  it("counts thinking in the scaled tokens of its budget", async () => {
    const { model } = streamingModel(
      async (request, hooks) => {
        if (request.thinking === "off") return answer("An SLM is a small language model.", hooks);
        await stream(endlessThoughts(), hooks.onThinking, hooks.signal);
        throw new Error("not reached");
      },
      { contextTokens: 2_048, supportsTools: true, switchesThinkingOff: true, tokenScale: 2 },
    );
    const { result, events } = await ask({ model });

    const budget = result.budgetSnapshots[0]!.thinkingBudgetTokens!;
    const stopped = ofType(events, "thinking_stopped");
    expect(stopped).toMatchObject([{ reason: "budget", budgetTokens: budget, answerStep: true }]);
    // The thinking of the stopped request, counted at the scale of 2, as the budget is.
    expect(stopped[0]!.thinkingTokens).toBe(Math.ceil(estimateTokens(result.thinking ?? "") * 2));
    expect(stopped[0]!.thinkingTokens).toBeGreaterThan(budget);
    const piece = estimateTokens(endlessThoughts().next().value as string);
    expect(stopped[0]!.thinkingTokens - budget).toBeLessThan(2 * piece + 2);
  });

  it("rejects with the question's abort during thinking, and takes no answer step", async () => {
    const controller = new AbortController();
    const reason = new Error("stopped by the user");
    let deltas = 0;
    const { model, requests } = streamingModel(async (_request, hooks) => {
      await stream(endlessThoughts(), hooks.onThinking, hooks.signal);
      throw new Error("not reached");
    });
    const events: Event[] = [];
    const harness = createHarness({ model, system: "You answer questions.", notes });

    await expect(
      harness.ask({
        messages: [{ role: "user", text: "What is an SLM?" }],
        signal: controller.signal,
        onThinking: () => {
          if (++deltas === 5) controller.abort(reason);
        },
        onEvent: (event) => events.push(event),
      }),
    ).rejects.toBe(reason);
    expect(requests).toHaveLength(1);
    expect(ofType(events, "thinking_stopped")).toEqual([]);
    expect(events.at(-1)?.type).toBe("error");
  });

  it("rejects with the question's own reason when the question is aborted after a stop, whether the adapter throws or returns", async () => {
    for (const ending of ["throws", "returns"] as const) {
      const controller = new AbortController();
      const reason = new Error("stopped by the user");
      const { model, requests } = streamingModel(async (_request, hooks) => {
        for (const piece of endlessThoughts()) {
          await Promise.resolve();
          hooks.onThinking?.(piece);
          if (hooks.signal?.aborted) {
            // The loop stopped the reply; the user stops the question before the adapter ends.
            controller.abort(reason);
            if (ending === "throws") throw hooks.signal.reason;
            return { text: "", calls: [], finish: "cut" };
          }
        }
        throw new Error("not reached");
      });
      const events: Event[] = [];
      await expect(
        createHarness({ model, system: "You answer questions.", notes, contextTokens: 2_048 }).ask({
          messages: [{ role: "user", text: "What is an SLM?" }],
          signal: controller.signal,
          onEvent: (event) => events.push(event),
        }),
      ).rejects.toBe(reason);
      expect(requests, ending).toHaveLength(1);
      expect(outline(events), ending).toEqual(["turn_start", "token_budget", "error"]);
    }
  });

  it("takes no answer step when a listener aborts the question on thinking_stopped", async () => {
    const controller = new AbortController();
    const reason = new Error("stopped by the user");
    const { model, requests } = streamingModel(async (_request, hooks) => {
      await stream(endlessThoughts(), hooks.onThinking, hooks.signal);
      throw new Error("not reached");
    });
    const events: Event[] = [];
    await expect(
      createHarness({ model, system: "You answer questions.", notes, contextTokens: 2_048 }).ask({
        messages: [{ role: "user", text: "What is an SLM?" }],
        signal: controller.signal,
        onEvent: (event) => {
          events.push(event);
          if (event.type === "thinking_stopped") controller.abort(reason);
        },
      }),
    ).rejects.toBe(reason);
    expect(requests).toHaveLength(1);
    // No token_budget for an answer step that is never sent.
    expect(outline(events)).toEqual(["turn_start", "token_budget", "thinking_stopped", "error"]);
  });

  it("ends the question when a listener aborts it on a stop that takes no answer step", async () => {
    // The adapter cannot switch thinking off, and the thinking always loops: the first request's stop
    // takes no answer step, and the nudge for text after it is stopped too. The listener aborts the
    // question on the first stop, or on the second, the last request's.
    for (const abortAt of [1, 2]) {
      const controller = new AbortController();
      const reason = new Error("stopped by the user");
      const { model, requests } = streamingModel(
        async (_request, hooks) => {
          await stream(again("I should look the word up once more. "), hooks.onThinking, hooks.signal);
          throw new Error("not reached");
        },
        { contextTokens: 8_192, supportsTools: true },
      );
      const events: Event[] = [];
      let stops = 0;
      await expect(
        createHarness({ model, system: "You answer questions.", notes }).ask({
          messages: [{ role: "user", text: "What is an SLM?" }],
          signal: controller.signal,
          onEvent: (event) => {
            events.push(event);
            if (event.type === "thinking_stopped" && ++stops === abortAt) controller.abort(reason);
          },
        }),
      ).rejects.toBe(reason);
      // No nudge and no token_budget for a request that is never sent, and no complete.
      const stopped = ["turn_start", "token_budget", "thinking_stopped"];
      expect(requests, `abort at stop ${abortAt}`).toHaveLength(abortAt);
      expect(outline(events), `abort at stop ${abortAt}`).toEqual(
        abortAt === 1 ? [...stopped, "error"] : [...stopped, "nudge_retry", "token_budget", "thinking_stopped", "error"],
      );
    }
  });

  it("ends the question when a listener aborts it on answer_stopped, and runs no call of the cut reply", async () => {
    const call = `<tool_call>{"name":"lookup","arguments":{"word":"SLM"}}</tool_call>\n`;
    for (const [label, plugins, piece] of [
      ["an answer", [], "The answer is 42 because of the data. "],
      ["a tool call", [glossary], call],
    ] as const) {
      const controller = new AbortController();
      const reason = new Error("stopped by the user");
      const { model, requests } = streamingModel(async (_request, hooks) => {
        await stream(again(piece), hooks.onText, hooks.signal);
        throw new Error("not reached");
      });
      const events: Event[] = [];
      await expect(
        createHarness({ model, system: "You answer questions.", notes, plugins: [...plugins] }).ask({
          messages: [{ role: "user", text: "What is an SLM?" }],
          signal: controller.signal,
          onEvent: (event) => {
            events.push(event);
            if (event.type === "answer_stopped") controller.abort(reason);
          },
        }),
      ).rejects.toBe(reason);
      expect(requests, label).toHaveLength(1);
      expect(outline(events), label).toEqual(["turn_start", "token_budget", "answer_stopped", "error"]);
    }
  });

  it("never sends a stopped request again, even when the adapter fails it with an error that is retried", async () => {
    const { model, requests } = streamingModel(async (request, hooks) => {
      if (request.thinking === "off") return answer("An SLM is a small language model.", hooks);
      try {
        await stream(endlessThoughts(), hooks.onThinking, hooks.signal);
      } catch {
        throw new ModelRequestError("Upstream overloaded", 503, { retryAfterMs: 1 });
      }
      throw new Error("not reached");
    });
    const { result, events } = await ask({ model });

    expect(requests.map((request) => request.thinking)).toEqual([undefined, "off"]);
    expect(ofType(events, "thinking_stopped")).toHaveLength(1);
    expect(result.text).toBe("An SLM is a small language model.");
  });

  it("passes the stop events and the output numbers through askWithHarness", async () => {
    const { model } = streamingModel(async (request, hooks) => {
      if (request.thinking === "off") return answer("An SLM is a small language model.", hooks);
      await stream(endlessThoughts(), hooks.onThinking, hooks.signal);
      throw new Error("not reached");
    });
    const types: string[] = [];
    const result = await askWithHarness({
      store: new MemoryDocumentStore(),
      model,
      documentIds: [],
      messages: [{ role: "user", text: "What is an SLM?" }],
      onEvent: (event) => types.push(event.type),
    });

    expect(types).toContain("thinking_stopped");
    expect(result.text).toBe("An SLM is a small language model.");
    const [first, second] = result.budgetSnapshots;
    expect(first?.outputTokens).toBeGreaterThan(0);
    expect(first?.thinkingBudgetTokens).toBeGreaterThan(0);
    expect(first?.toolListTokens).toBe(0);
    expect(second?.thinkingBudgetTokens).toBe(0);
  });

  it("keeps the whole answer of an adapter that could not stop, and streams it once", async () => {
    // As a reply that comes whole: its thinking reported at the end, with the answer already written.
    const thinking = [...take(endlessThoughts(), 400)].join("");
    const { model, requests } = streamingModel(async (_request, hooks) => {
      hooks.onThinking?.(thinking);
      hooks.onText?.("An SLM is a small language model.");
      return { text: "An SLM is a small language model.", thinking, calls: [], finish: "complete" };
    });
    const { result, events, streamed } = await ask({ model, contextTokens: 2_048 });

    expect(requests).toHaveLength(1);
    expect(ofType(events, "thinking_stopped")).toEqual([]);
    expect(streamed).toEqual(["An SLM is a small language model."]);
    expect(result.text).toBe("An SLM is a small language model.");
    expect(result.thinking).toBe(thinking);
    expect(result.answered).toBe(true);
  });

  it("keeps nothing after a stop the adapter ignored when its reply is cut, and takes the answer step", async () => {
    const { model, requests } = streamingModel(async (request, hooks) => {
      if (request.thinking === "off") return answer("An SLM is a small language model.", hooks);
      const thinking = await stream(take(endlessThoughts(), 400), hooks.onThinking, hooks.signal, true);
      await stream(["The answer is"], hooks.onText, hooks.signal, true);
      return { text: "The answer is", thinking, calls: [], finish: "cut", finishReason: "length" };
    });
    const { result, events, streamed } = await ask({ model, contextTokens: 2_048 });

    expect(requests.map((request) => request.thinking)).toEqual([undefined, "off"]);
    expect(ofType(events, "thinking_stopped")).toHaveLength(1);
    // Nothing that came after the stop was streamed or kept: not the text, nor the thinking.
    expect(streamed.join("")).toBe("An SLM is a small language model.");
    expect(result.text).toBe("An SLM is a small language model.");
    const stoppedAt = ofType(events, "thinking_stopped")[0]!.thinkingTokens;
    expect(estimateTokens(result.thinking ?? "")).toBeLessThanOrEqual(stoppedAt);
  });

  it("checks the whole answer of an adapter that could not stop for a loop", async () => {
    const thinking = [...take(endlessThoughts(), 400)].join("");
    const looping = `Intro.\n${"The answer is 42 because of the data. ".repeat(10)}`;
    const { model, requests } = streamingModel(async (_request, hooks) => {
      hooks.onThinking?.(thinking);
      hooks.onText?.(looping);
      return { text: looping, thinking, calls: [], finish: "complete" };
    });
    const { result, events, streamed } = await ask({ model, contextTokens: 2_048 });

    expect(requests).toHaveLength(1);
    expect(ofType(events, "thinking_stopped")).toEqual([]);
    expect(ofType(events, "answer_stopped")).toMatchObject([{ keptCharacters: "Intro.\nThe answer is 42 because of the data.".length }]);
    expect(result.text).toBe("Intro.\nThe answer is 42 because of the data.");
    expect(streamed).toEqual(["Intro.\nThe answer is 42 because of the data."]);
  });

  it("keeps the answer of the OpenAI adapter when its reply comes whole, thinking and all", async () => {
    const reasoning = [...take(endlessThoughts(), 400)].join("");
    const bodies: Array<Record<string, unknown>> = [];
    const model = createOpenAiAdapter({
      baseUrl: "http://localhost:11434/v1",
      model: "a-thinking-model",
      contextTokens: 2_048,
      stream: false,
      fetch: (async (_url: string | URL | Request, init?: RequestInit) => {
        bodies.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
        const message = { role: "assistant", content: "An SLM is a small language model.", reasoning_content: reasoning };
        return new Response(JSON.stringify({ choices: [{ message, finish_reason: "stop" }] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }) as typeof fetch,
    });
    const { result, events } = await ask({ model });

    expect(bodies).toHaveLength(1);
    expect(bodies[0]?.max_tokens).toBe(result.budgetSnapshots[0]?.outputTokens);
    expect(ofType(events, "thinking_stopped")).toEqual([]);
    expect(result.text).toBe("An SLM is a small language model.");
    expect(result.thinking).toBe(reasoning.trim());
  });
});

/** A scripted model whose adapter switches thinking off, so that the loop holds thinking to a budget
 *  and reports it. */
const switching = (script: readonly ScriptedStep[], capabilities: ModelCapabilities = {}) =>
  scriptedModel(script, { capabilities: { contextTokens: 8_192, supportsTools: true, switchesThinkingOff: true, ...capabilities } });

/** Text of at least `tokens` tokens. */
const filler = (tokens: number) => {
  let text = "";
  while (estimateTokens(text) < tokens) text += "word ";
  return text;
};

/** What a request holds, counted with the loop's own estimators: its system text, each message, the
 *  opening of the reply, and its tool list as the adapter writes it (else as JSON). */
function sentTokens(request: ModelRequest, toolListText?: ModelCapabilities["toolListText"]): number {
  let tokens = estimateSystemTokens(request.system) + REPLY_TOKENS;
  for (const message of request.messages) tokens += estimateMessageTokens(message);
  if (request.tools?.length) {
    tokens += estimateTokens(toolListText ? toolListText(request.tools, request.toolChoice ?? "auto") : JSON.stringify(request.tools));
  }
  return tokens;
}

describe("output room", () => {
  it("asks for the window, minus the request with its tool list, minus a margin", async () => {
    for (const [contextTokens, margin, answerRoom] of [
      [1_024, 32, 256],
      [2_048, 41, 512],
      [4_096, 82, 512],
      [8_192, 164, 1_024],
    ] as const) {
      const scripted = switching([{ text: "An SLM is a small language model." }]);
      const { result } = await ask({ model: scripted.model, plugins: [glossary], contextTokens });
      const request = scripted.requests[0]!.request;
      const snapshot = result.budgetSnapshots[0]!;

      expect(snapshot.toolListTokens).toBe(estimateTokens(JSON.stringify([lookup])));
      expect(snapshot.totalSentTokens).toBe(snapshot.systemTokens + snapshot.historyTokens + snapshot.toolListTokens!);
      expect(snapshot.freeTokens).toBe(contextTokens - snapshot.totalSentTokens);
      expect(request.maxOutputTokens).toBe(contextTokens - snapshot.totalSentTokens - margin);
      expect(snapshot.outputTokens).toBe(request.maxOutputTokens);
      const output = snapshot.outputTokens!;
      expect(snapshot.thinkingBudgetTokens).toBe(Math.min(Math.floor(output / 2), output - answerRoom));
      expect("thinking" in request).toBe(false);
    }
  });

  it("asks for no thinking when the request leaves too little room, and for at least 64 tokens", async () => {
    // In 4,096 tokens the answer keeps 512 and the margin is 82: a request over 3,374 tokens leaves
    // thinking less than 128.
    const tight = switching([{ text: "Hi." }]);
    const { result } = await ask({ model: tight.model, contextTokens: 4_096, system: filler(3_400) }, "Hello");
    const snapshot = result.budgetSnapshots[0]!;
    expect(snapshot.totalSentTokens).toBeGreaterThan(3_374);
    expect(snapshot.thinkingBudgetTokens).toBe(0);
    expect(tight.requests[0]!.request.thinking).toBe("off");
    expect(tight.requests[0]!.request.maxOutputTokens).toBe(4_096 - snapshot.totalSentTokens - 82);

    // A request larger than the window still asks for 64 tokens.
    const over = scriptedModel([{ text: "Hi." }]);
    await ask({ model: over.model, contextTokens: 1_024, system: filler(1_500) }, "Hello");
    expect(over.requests[0]!.request.maxOutputTokens).toBe(64);
    expect(over.requests[0]!.request.thinking).toBe("off");
  });

  it("counts the tool list as the adapter writes it, which may differ for the answer", async () => {
    const written: Array<"auto" | "none"> = [];
    const toolListText = (tools: readonly ToolDeclaration[], toolChoice: "auto" | "none") => {
      written.push(toolChoice);
      return toolChoice === "none" ? "" : `Tools: ${tools.map((tool) => tool.name).join(", ")}`;
    };
    const scripted = scriptedModel(
      [{ text: "", calls: [{ name: "lookup", args: { word: "SLM" } }] }, { text: "An SLM is a small language model." }],
      { capabilities: { contextTokens: 8_192, supportsTools: true, toolListText } },
    );
    // Two turns: the tools phase, then the answer (toolChoice "none").
    const { result } = await ask({ model: scripted.model, plugins: [glossary], maxTurns: 2 });
    expect(scripted.requests.map((sent) => sent.request.toolChoice)).toEqual(["auto", "none"]);
    const [tools, answer] = result.budgetSnapshots;
    expect(tools?.toolListTokens).toBe(estimateTokens("Tools: lookup"));
    expect(answer?.toolListTokens).toBe(0);
    for (const snapshot of [tools, answer]) {
      expect(snapshot!.totalSentTokens).toBe(
        snapshot!.systemTokens + snapshot!.historyTokens + snapshot!.activeToolsTokens + snapshot!.standInsTokens + snapshot!.toolListTokens!,
      );
    }
    // Asked once for each tool choice, not once per request.
    expect(written.sort()).toEqual(["auto", "none"]);
  });

  it("never asks for more than the model's own output limit", async () => {
    const roomy = switching([{ text: "Hi." }], { outputTokens: 1_600.7 });
    const { result } = await ask({ model: roomy.model }, "Hello");
    expect(roomy.requests[0]!.request.maxOutputTokens).toBe(1_600);
    // 800 for thinking would leave the answer less than its 1,024.
    expect(result.budgetSnapshots[0]!.thinkingBudgetTokens).toBe(576);

    const small = scriptedModel([{ text: "Hi." }], { capabilities: { contextTokens: 8_192, outputTokens: 300 } });
    await ask({ model: small.model }, "Hello");
    expect(small.requests[0]!.request.maxOutputTokens).toBe(300);
    expect(small.requests[0]!.request.thinking).toBe("off");
  });

  it("takes thinking's share from thinkingShare, and refuses a share outside 0 to 1", async () => {
    for (const [thinkingShare, budgetOf] of [
      [0.25, (output: number) => Math.floor(output / 4)],
      [1, (output: number) => output - 1_024],
      [0, () => 0],
    ] as const) {
      const scripted = switching([{ text: "Hi." }]);
      const { result } = await ask({ model: scripted.model, thinkingShare }, "Hello");
      const snapshot = result.budgetSnapshots[0]!;
      expect(snapshot.thinkingBudgetTokens).toBe(budgetOf(snapshot.outputTokens!));
      expect(scripted.requests[0]!.request.thinking).toBe(thinkingShare === 0 ? "off" : undefined);
    }

    for (const bad of [-0.1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, "0.5"]) {
      const scripted = scriptedModel([{ text: "never" }]);
      await expect(ask({ model: scripted.model, thinkingShare: bad as number })).rejects.toThrow(
        `thinkingShare must be a finite number from 0 to 1, got ${String(bad)}.`,
      );
      expect(scripted.requests).toEqual([]);
    }

    // askWithHarness passes it on.
    const store = new MemoryDocumentStore();
    const messages = [{ role: "user" as const, text: "Hello" }];
    const refused = scriptedModel([{ text: "never" }]);
    await expect(askWithHarness({ store, model: refused.model, documentIds: [], messages, thinkingShare: 2 })).rejects.toThrow(
      /thinkingShare/,
    );
    const off = scriptedModel([{ text: "Hi." }]);
    await askWithHarness({ store, model: off.model, documentIds: [], messages, thinkingShare: 0 });
    expect(off.requests[0]!.request.thinking).toBe("off");
  });

  it("reports a thinking budget only when the adapter switches thinking off, and decides on thinking as before", async () => {
    const store = new MemoryDocumentStore();
    for (const switchesThinkingOff of [true, false, undefined]) {
      const capabilities: ModelCapabilities = {
        contextTokens: 4_096,
        supportsTools: true,
        ...(switchesThinkingOff === undefined ? {} : { switchesThinkingOff }),
      };
      const holds = switchesThinkingOff === true;
      const label = `switchesThinkingOff ${String(switchesThinkingOff)}`;

      // Room for thinking: the request asks for it either way.
      const roomy = scriptedModel([{ text: "Hi." }], { capabilities });
      const { result } = await ask({ model: roomy.model }, "Hello");
      const snapshot = result.budgetSnapshots[0]!;
      const output = snapshot.outputTokens!;
      if (holds) expect(snapshot.thinkingBudgetTokens, label).toBe(Math.min(Math.floor(output / 2), output - 512));
      else expect("thinkingBudgetTokens" in snapshot, label).toBe(false);
      expect(Object.keys(snapshot).at(-1), label).toBe(holds ? "thinkingBudgetTokens" : "outputTokens");
      expect("thinking" in roomy.requests[0]!.request, label).toBe(false);

      // Too little room: the request asks for no thinking either way.
      const tight = scriptedModel([{ text: "Hi." }], { capabilities });
      const squeezed = (await ask({ model: tight.model, system: filler(3_400) }, "Hello")).result.budgetSnapshots[0]!;
      if (holds) expect(squeezed.thinkingBudgetTokens, label).toBe(0);
      else expect("thinkingBudgetTokens" in squeezed, label).toBe(false);
      expect(tight.requests[0]!.request.thinking, label).toBe("off");

      // The files layer's snapshot, and the one its event carries, do the same.
      const asked = scriptedModel([{ text: "Hi." }], { capabilities });
      const snapshots: unknown[] = [];
      const files = await askWithHarness({
        store,
        model: asked.model,
        documentIds: [],
        messages: [{ role: "user", text: "Hello" }],
        onEvent: (event) => {
          if (event.type === "token_budget") snapshots.push(event.snapshot);
        },
      });
      const turn = files.budgetSnapshots[0]!;
      expect(snapshots, label).toEqual([turn]);
      if (holds) expect(turn.thinkingBudgetTokens, label).toBe(Math.min(Math.floor(turn.outputTokens! / 2), turn.outputTokens! - 512));
      else expect("thinkingBudgetTokens" in turn, label).toBe(false);
      expect("thinking" in asked.requests[0]!.request, label).toBe(false);
    }
  });

  it("counts every text it sends: its notes, a nudge, and the plugins' blocks as they are sent", async () => {
    // A system block and two first-user blocks, which go in front of the question as one part.
    const blocks = ["The glossary has 12 words.", "Words are listed by topic."];
    const blocksTokens = blocks.reduce((sum, text) => sum + estimateTokens(text), 0);
    const withBlocks: Plugin = {
      name: "glossary",
      start: () => ({
        tools: [{ declaration: lookup, execute: async (args) => ({ meaning: `${String(args.word)}: a small language model` }) }],
        context: () => [
          { placement: "system", text: "Use lookup for words of the glossary." },
          ...blocks.map((text) => ({ placement: "first-user" as const, text })),
        ],
      }),
    };
    const call: ScriptedStep = { text: "", calls: [{ id: "c1", name: "lookup", args: { word: "SLM" } }] };
    const done: ScriptedStep = { text: "An SLM is a small language model." };
    const runs: Array<[string, ScriptedStep[], number, string[]]> = [
      ["the final-answer note, then the nudge for text", [call, { text: "" }, done], 2, ["no_text"]],
      ["the nudge after an empty reply", [{ text: "" }, done], 8, ["empty"]],
      [
        "the nudge after a malformed call",
        [{ text: "", calls: [{ name: "lookup", args: {}, problem: "Malformed JSON arguments" }], finish: "malformed_call" }, done],
        8,
        ["malformed_call"],
      ],
    ];
    const toolLists: Array<ModelCapabilities["toolListText"]> = [
      undefined,
      (tools, toolChoice) => (toolChoice === "none" ? "\n\nAnswer now." : `\n\nTools: ${tools.map((tool) => tool.name).join(", ")}`),
    ];
    for (const toolListText of toolLists) {
      for (const [label, script, maxTurns, nudges] of runs) {
        const scripted = scriptedModel(script, {
          capabilities: { contextTokens: 8_192, supportsTools: true, ...(toolListText ? { toolListText } : {}) },
        });
        const { result, events } = await ask({ model: scripted.model, plugins: [withBlocks], maxTurns });
        expect(ofType(events, "nudge_retry").map((event) => event.reason), label).toEqual(nudges);
        expect(scripted.left(), label).toBe(0);
        expect(result.budgetSnapshots, label).toHaveLength(scripted.requests.length);
        scripted.requests.forEach(({ request }, at) => {
          const where = `${label}, ${toolListText ? "toolListText" : "JSON"}, request ${at + 1}`;
          const snapshot = result.budgetSnapshots[at]!;
          const sent = sentTokens(request, toolListText);
          expect(snapshot.totalSentTokens, where).toBe(sent);
          // The parts add up, with the blocks counted once.
          const { systemTokens, historyTokens, activeToolsTokens, standInsTokens, toolListTokens } = snapshot;
          expect(systemTokens + blocksTokens + historyTokens + activeToolsTokens + standInsTokens + toolListTokens!, where).toBe(sent);
          // And the room the request leaves is worked out from all of it.
          expect(snapshot.freeTokens, where).toBe(8_192 - sent);
          expect(request.maxOutputTokens, where).toBe(8_192 - sent - 164);
        });
        // The loop's own texts were sent: the final-answer note in the final turn, and the nudge last.
        if (maxTurns === 2) {
          for (const { request } of scripted.requests.slice(1)) {
            expect(request.messages, label).toContainEqual({ role: "user", parts: [{ text: notes.finalAnswer }] });
          }
        }
        expect(scripted.requests.at(-1)!.request.messages.at(-1), label).toEqual({
          role: "user",
          parts: [{ text: { no_text: notes.noAnswerText, empty: notes.emptyReply, malformed_call: notes.malformedCall }[nudges[0]!]! }],
        });
      }
    }
  });

  it("counts every text it sends through askWithHarness: the files, the notes and a nudge", async () => {
    const store = new MemoryDocumentStore();
    await store.put(await ingestDocument({ id: "notes", name: "notes.txt", text: "An SLM is a small language model.\nIt runs in a browser." }));
    const log = Array.from({ length: 400 }, (_, i) => `2026-03-01T10:${String(Math.floor(i / 60)).padStart(2, "0")}:${String(i % 60).padStart(2, "0")}Z INFO request ${i} served`);
    await store.put(await ingestDocument({ id: "log", name: "service.log", text: log.join("\n") }));
    const scripted = scriptedModel([
      { text: "", calls: [{ id: "c1", name: "read_document", args: { document_id: "log", start_line: 1, end_line: 5 } }] },
      { text: "" },
      { text: "An SLM is a small language model (notes.txt L1)." },
    ]);
    const result = await askWithHarness({
      store,
      model: scripted.model,
      documentIds: ["notes", "log"],
      messages: [{ role: "user", text: "What is an SLM?" }],
      budget: { inlineTokens: 300 },
      maxTurns: 2,
    });

    expect(result.coverage.notes?.placement).toBe("inline");
    expect(result.coverage.log?.placement).toBe("card");
    expect(result.events.filter((event) => event.type === "nudge_retry").map((event) => event.reason)).toEqual(["no_text"]);
    // The final turn sends the final-answer note after the tool round, and then the nudge too.
    const [first, second, third] = scripted.requests.map(({ request }) => request.messages);
    expect(second!.map((message) => message.role)).toEqual([...first!.map((message) => message.role), "tools", "user"]);
    expect(third).toEqual([...second!, { role: "user", parts: [{ text: expect.any(String) }] }]);
    expect(result.budgetSnapshots).toHaveLength(3);
    scripted.requests.forEach(({ request }, at) => {
      const snapshot = result.budgetSnapshots[at]!;
      const sent = sentTokens(request);
      expect(snapshot.totalSentTokens, `request ${at + 1}`).toBe(sent);
      const { systemTokens, inlineDocsTokens, docCardsTokens, historyTokens, activeToolsTokens, standInsTokens, toolListTokens } = snapshot;
      expect(systemTokens + inlineDocsTokens + docCardsTokens + historyTokens + activeToolsTokens + standInsTokens + toolListTokens!).toBe(sent);
      expect(request.maxOutputTokens, `request ${at + 1}`).toBe(8_192 - sent - 164);
    });
  });

  it("makes room for a nudge before it sends it, and still sends the nudge", async () => {
    // In 4,096 tokens a request may take 3,584. Two tool rounds of about 1,300 tokens fit, and so
    // does the final turn's request; with its nudge for text, a long note here, it would not: the
    // guard counts the nudge, makes the older round a stand-in, and the request still ends with it.
    const page = filler(1_300);
    const pages: Plugin = { name: "pages", start: () => ({ tools: [{ declaration: lookup, execute: async () => ({ page }) }] }) };
    const nudge: ModelMessage = { role: "user", parts: [{ text: `${notes.noAnswerText} ${filler(900)}` }] };
    const scripted = scriptedModel(
      [
        { text: "", calls: [{ id: "c1", name: "lookup", args: { word: "SLM" } }] },
        { text: "", calls: [{ id: "c2", name: "lookup", args: { word: "LLM" } }] },
        { text: "" },
        { text: "An SLM is a small language model." },
      ],
      { capabilities: { contextTokens: 4_096, supportsTools: true } },
    );
    const events: Event[] = [];
    const result = await createHarness({
      model: scripted.model,
      system: "You answer questions.",
      notes: { ...notes, noAnswerText: nudge.parts[0]!.text },
      plugins: [pages],
      maxTurns: 3,
    }).ask({ messages: [{ role: "user", text: "What is an SLM?" }], onEvent: (event) => events.push(event) });

    const [, , final, nudged] = scripted.requests.map(({ request }) => request);
    expect(sentTokens(final!)).toBeLessThanOrEqual(3_584);
    expect(sentTokens(final!) + estimateMessageTokens(nudge)).toBeGreaterThan(3_584);
    expect(outline(events).slice(-4)).toEqual(["nudge_retry", "masking_applied", "token_budget", "complete"]);
    const shape = (message: ModelMessage) => (message.role === "tools" ? message.answers[0]!.result.dropped === true : message.role);
    expect(nudged!.messages.map(shape)).toEqual(["user", true, false, "user", "user"]);
    expect(nudged!.messages.at(-1)).toEqual(nudge);
    const snapshot = result.budgetSnapshots.at(-1)!;
    expect(snapshot.totalSentTokens).toBe(sentTokens(nudged!));
    expect(snapshot.totalSentTokens).toBeLessThanOrEqual(3_584);
    expect(nudged!.maxOutputTokens).toBe(4_096 - snapshot.totalSentTokens - 82);
    expect(result.text).toBe("An SLM is a small language model.");
  });
});

describe("nudges", () => {
  it("ask for no thinking after an empty reply or a reply with no text, and keep it after a malformed call", async () => {
    const empty = scriptedModel([{ text: "" }, { text: "An SLM is a small language model." }]);
    await ask({ model: empty.model, plugins: [glossary] });
    expect(empty.requests.map((sent) => sent.request.thinking)).toEqual([undefined, "off"]);
    expect(empty.requests[1]!.request.messages.at(-1)).toEqual({ role: "user", parts: [{ text: notes.emptyReply }] });

    const noText = scriptedModel([{ text: "" }, { text: "Hello." }]);
    await ask({ model: noText.model }, "Hello");
    expect(noText.requests.map((sent) => sent.request.thinking)).toEqual([undefined, "off"]);
    expect(noText.requests[1]!.request.messages.at(-1)).toEqual({ role: "user", parts: [{ text: notes.noAnswerText }] });

    const malformed = scriptedModel([
      { text: "", calls: [{ name: "lookup", args: {}, problem: "Malformed JSON arguments" }], finish: "malformed_call" },
      { text: "An SLM is a small language model." },
    ]);
    await ask({ model: malformed.model, plugins: [glossary] });
    expect(malformed.requests.map((sent) => sent.request.thinking)).toEqual([undefined, undefined]);
    expect(malformed.requests[1]!.request.messages.at(-1)).toEqual({ role: "user", parts: [{ text: notes.malformedCall }] });

    for (const sent of [...empty.requests, ...noText.requests, ...malformed.requests]) {
      expect(sent.request.maxOutputTokens).toBeGreaterThan(0);
    }
  });
});

describe("text an adapter retracts", () => {
  it("is dropped from the text held back after a tool tag", async () => {
    const reasoning = 'Plan: call <tool_call>{"name":';
    const { model } = streamingModel(async (_request, hooks) => {
      hooks.onText?.(reasoning);
      hooks.onTextRetract?.(reasoning);
      hooks.onThinking?.(reasoning);
      hooks.onText?.("An SLM is a small language model.");
      return { text: "An SLM is a small language model.", thinking: reasoning, calls: [] };
    });
    const { result, streamed } = await ask({ model, plugins: [glossary] });
    // The text before the tag was shown before the retraction; the tag no longer holds back the answer.
    expect(streamed).toEqual(["Plan: call ", "An SLM is a small language model."]);
    expect(result.text).toBe("An SLM is a small language model.");
    expect(result.thinking).toBe(reasoning);
  });

  it("is dropped from a partial tag held back, and from the text the loop check reads", async () => {
    const unit = "The answer is 42 because of the data. ";
    const { model } = streamingModel(async (_request, hooks, index) => {
      if (index === 0) {
        hooks.onText?.("Let me see <too");
        hooks.onTextRetract?.("Let me see <too");
        hooks.onText?.("Done.");
        return { text: "Done.", calls: [] };
      }
      // Five copies, retracted, then a sixth: no loop in the reply's own text.
      hooks.onText?.(unit.repeat(5));
      hooks.onTextRetract?.(unit.repeat(5));
      hooks.onText?.(unit);
      return { text: unit, calls: [] };
    });
    const first = await ask({ model, plugins: [glossary] });
    expect(first.streamed).toEqual(["Let me see ", "Done."]);

    const second = await ask({ model });
    expect(ofType(second.events, "answer_stopped")).toEqual([]);
    expect(second.result.text).toBe(unit);
  });
});
