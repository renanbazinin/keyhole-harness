// From the Studio's test/state-fixes.test.ts (tiny-harness-studio at 12757f9): the cases that test only the harness.
import { describe, expect, expectTypeOf, it } from "vitest";
import type { TextRetractHooks } from "../src/adapters/openai.js";
import type { WebLlmUsageReport } from "../src/adapters/webllm.js";
import {
  askWithHarness,
  ingestDocument,
  MemoryDocumentStore,
  ModelRequestError,
  type GenerateText,
  type GenerateTextUsage,
  type ModelAdapter,
  type ModelReply,
  type SendHooks,
} from "../src/harness/index.js";

/** A store with one searchable log, so the harness runs its tools phase. */
async function searchableStore(id: string): Promise<MemoryDocumentStore> {
  const store = new MemoryDocumentStore();
  const text = Array.from({ length: 450 }, (_, i) => `2026-12-01T10:00:00Z INFO line ${i + 1} payload`).join("\n");
  await store.put(await ingestDocument({ id, name: "big.log", text }));
  return store;
}

/** A model whose first send streams `firstStream`, then fails with a retryable server error. */
function flakyModel(firstStream: string[], answer: string): { model: ModelAdapter; sends: () => number } {
  let sends = 0;
  const model: ModelAdapter = {
    id: "flaky",
    capabilities: { contextTokens: 8_192, supportsTools: true },
    async send(_request, hooks): Promise<ModelReply> {
      sends += 1;
      if (sends === 1) {
        for (const piece of firstStream) hooks?.onText?.(piece);
        throw new ModelRequestError("Upstream overloaded", 503);
      }
      hooks?.onText?.(answer);
      return { text: answer, calls: [] };
    },
  };
  return { model, sends: () => sends };
}

describe("askWithHarness: the tools-phase stream filter restarts with every retry", () => {
  it("streams the retried reply after a failed attempt that reached a tool tag", async () => {
    const store = await searchableStore("log1");
    const { model, sends } = flakyModel(["Let me look. ", '<tool_call>{"name":"search_document"'], "Line 3 says hello (big.log L3).");
    const streamed: string[] = [];
    const result = await askWithHarness({
      store,
      model,
      documentIds: ["log1"],
      messages: [{ role: "user", text: "What does line 3 say?" }],
      onText: (delta) => streamed.push(delta),
    });
    expect(sends()).toBe(2);
    expect(result.text).toBe("Line 3 says hello (big.log L3).");
    // The retried reply streams (before the fix the stale tool tag swallowed it).
    expect(streamed.join("")).toBe("Let me look. Line 3 says hello (big.log L3).");
  });

  it("does not prefix the retried reply with a partial tag the failed attempt held back", async () => {
    const store = await searchableStore("log2");
    const { model, sends } = flakyModel(["Checking <tool"], "No errors in big.log (big.log L1).");
    const streamed: string[] = [];
    const events: string[] = [];
    await askWithHarness({
      store,
      model,
      documentIds: ["log2"],
      messages: [{ role: "user", text: "Any errors?" }],
      onText: (delta) => streamed.push(delta),
      onEvent: (event) => {
        if (event.type === "text_delta") events.push(event.delta);
      },
    });
    expect(sends()).toBe(2);
    expect(streamed.join("")).toBe("Checking No errors in big.log (big.log L1).");
    expect(streamed.join("")).not.toContain("<tool");
    expect(events.join("")).toBe(streamed.join(""));
  });
});

describe("shared hook and usage types", () => {
  it("lets adapters retract streamed text through SendHooks (no cast needed)", () => {
    const retracted: string[] = [];
    const hooks: SendHooks = { onText: () => undefined, onTextRetract: (text) => retracted.push(text) };
    hooks.onTextRetract?.("reasoning");
    expect(retracted).toEqual(["reasoning"]);
    expectTypeOf<SendHooks["onTextRetract"]>().toEqualTypeOf<((text: string) => void) | undefined>();
    expectTypeOf<TextRetractHooks>().toEqualTypeOf<Pick<SendHooks, "onTextRetract">>();
  });

  it("lets generateText report the provider's raw usage through onUsage", () => {
    type OnUsage = NonNullable<Parameters<GenerateText>[0]["onUsage"]>;
    expectTypeOf<Parameters<OnUsage>[0]>().toEqualTypeOf<GenerateTextUsage>();
    expectTypeOf<WebLlmUsageReport>().toEqualTypeOf<GenerateTextUsage>();
    const seen: GenerateTextUsage[] = [];
    const onUsage: OnUsage = (usage) => seen.push(usage);
    onUsage({ outputTokens: 3, providerUsage: { extra: { decode_tokens_per_s: 20 } } });
    expect(seen[0]?.providerUsage).toEqual({ extra: { decode_tokens_per_s: 20 } });
  });
});
