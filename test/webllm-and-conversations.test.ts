// From the Studio's test/webllm-and-conversations.test.ts (tiny-harness-studio at 12757f9): the cases that test only the harness.
import { describe, expect, it } from "vitest";
import { prebuiltAppConfig } from "@mlc-ai/web-llm";
import { createOpenAiAdapter } from "../src/adapters/openai.js";
import {
  createWebLlmAdapter,
  DEFAULT_WEBLLM_MODEL,
  stripThinkTags,
  WEBLLM_PRESETS,
  type WebLlmEngineLike,
} from "../src/adapters/webllm.js";
import {
  askWithHarness,
  createHarness,
  detectLanguageDirective,
  estimateTokens,
  MemoryDocumentStore,
  parseToolCallsFromText,
  type ModelAdapter,
  type ModelRequest,
  type ToolDeclaration,
} from "../src/index.js";
import { createJsSandboxTool } from "../src/sandbox/index.js";

describe("WebLLM model catalog & worker freeze guards", () => {
  it("verifies every preset ID exists verbatim in @mlc-ai/web-llm prebuiltAppConfig", () => {
    const catalogIds = new Set(prebuiltAppConfig.model_list.map((m) => m.model_id));
    expect(catalogIds.has(DEFAULT_WEBLLM_MODEL)).toBe(true);
    expect(DEFAULT_WEBLLM_MODEL).toBe("gemma-2-2b-it-q4f16_1-MLC");

    const presetIds = new Set(WEBLLM_PRESETS.map((p) => p.id));
    expect(presetIds.has("Qwen3.5-0.8B-q4f16_1-MLC")).toBe(true);
    expect(presetIds.has("gemma3-1b-it-q4f16_1-MLC")).toBe(true);
    expect(presetIds.has("Qwen3.5-2B-q4f16_1-MLC")).toBe(true);

    for (const preset of WEBLLM_PRESETS) {
      expect(catalogIds.has(preset.id), `Missing from WebLLM catalog: ${preset.id}`).toBe(true);
      expect(preset.contextTokens).toBeLessThanOrEqual(4096);
    }
  });

  it("caps WebLLM contextTokens safely at 4,096 and never falls back to main-thread inference when worker fails", async () => {
    const adapter = createWebLlmAdapter({
      modelId: "gemma-2-2b-it-q4f16_1-MLC",
      contextTokens: 32_768,
    });
    expect(adapter.capabilities.contextTokens).toBe(4096);

    // Simulate browser with WebGPU present, but worker constructor fails
    const origNav = globalThis.navigator;
    Object.defineProperty(globalThis, "navigator", {
      value: {
        gpu: {
          requestAdapter: async () => ({ info: { vendor: "test-gpu" }, features: new Set(["shader-f16"]) }),
        },
      },
      configurable: true,
    });

    try {
      const brokenWorkerAdapter = createWebLlmAdapter({
        modelId: "gemma-2-2b-it-q4f16_1-MLC",
        createWorker: () => {
          throw new Error("Simulated worker spawn failure");
        },
      });
      await expect(brokenWorkerAdapter.load()).rejects.toThrow(/worker failed/i);
    } finally {
      Object.defineProperty(globalThis, "navigator", {
        value: origNav,
        configurable: true,
      });
    }
  });

  it("streams pre-opened & explicit <think> blocks for Qwen 3.5 0.8B, uses safe sampling, and supports dynamic setEnableThinking", async () => {
    const capturedRequests: Array<Record<string, unknown>> = [];
    let mode: "explicit" | "preopened" | "redundant" | "disabled" = "explicit";

    const mockEngine: WebLlmEngineLike = {
      chat: {
        completions: {
          async create(req: Record<string, unknown>) {
            capturedRequests.push(req);
            if (req.stream) {
              async function* gen() {
                if (mode === "preopened") {
                  yield { choices: [{ delta: { content: "The user greeted me in Hebrew</th" }, finish_reason: null }] };
                  yield { choices: [{ delta: { content: "ink>\nשלום אחי! איך אפשר לעזור?" }, finish_reason: "stop" }] };
                } else if (mode === "redundant") {
                  yield { choices: [{ delta: { content: "<think>step 1</thi" }, finish_reason: null }] };
                  yield { choices: [{ delta: { content: "nk>\nFinal ok" }, finish_reason: "stop" }] };
                } else {
                  yield { choices: [{ delta: { content: "<think>internal" }, finish_reason: null }] };
                  yield { choices: [{ delta: { content: " thoughts</think>\nשלום אחי!" }, finish_reason: "stop" }] };
                }
              }
              return gen();
            }
            return {
              choices: [
                {
                  message: { content: "<think>hidden</think>Hello there!" },
                  finish_reason: "stop",
                },
              ],
              usage: { prompt_tokens: 120, completion_tokens: 12 },
            };
          },
        },
      },
    };

    const adapter = createWebLlmAdapter({
      modelId: "Qwen3.5-0.8B-q4f16_1-MLC",
      enableThinking: true,
      engine: mockEngine,
    });

    // 1. Standard <think>...</think>
    const streamedText1: string[] = [];
    const streamedThink1: string[] = [];
    const reply1 = await adapter.send(
      { system: "Be helpful", messages: [{ role: "user", parts: [{ text: "היי" }] }] },
      { onText: (d) => streamedText1.push(d), onThinking: (d) => streamedThink1.push(d) },
    );
    expect(streamedText1.join("")).toBe("שלום אחי!");
    expect(streamedThink1.join("").trim()).toBe("internal thoughts");
    expect(reply1.text).toBe("שלום אחי!");
    expect(reply1.thinking).toBe("internal thoughts");
    expect(capturedRequests[0]?.repetition_penalty).toBe(1);
    expect(capturedRequests[0]?.presence_penalty).toBe(1.2);
    expect(capturedRequests[0]?.temperature).toBe(0.7);
    expect(capturedRequests[0]?.top_p).toBe(0.95);
    expect(capturedRequests[0]?.extra_body).toEqual({ enable_thinking: true });

    // 2. Pre-opened <think>\n (no opening <think> in delta, only </think> split across chunks)
    mode = "preopened";
    const streamedText2: string[] = [];
    const streamedThink2: string[] = [];
    const reply2 = await adapter.send(
      { system: "Be helpful", messages: [{ role: "user", parts: [{ text: "היי אחי" }] }] },
      { onText: (d) => streamedText2.push(d), onThinking: (d) => streamedThink2.push(d) },
    );
    expect(streamedThink2.join("").trim()).toBe("The user greeted me in Hebrew");
    expect(streamedText2.join("")).toBe("שלום אחי! איך אפשר לעזור?");
    expect(reply2.thinking).toBe("The user greeted me in Hebrew");
    expect(reply2.text).toBe("שלום אחי! איך אפשר לעזור?");

    // 3. Redundant <think> emitted despite startInsideThink=true
    mode = "redundant";
    const streamedText3: string[] = [];
    const streamedThink3: string[] = [];
    const reply3 = await adapter.send(
      { system: "Be helpful", messages: [{ role: "user", parts: [{ text: "Test" }] }] },
      { onText: (d) => streamedText3.push(d), onThinking: (d) => streamedThink3.push(d) },
    );
    expect(streamedThink3.join("").trim()).toBe("step 1");
    expect(streamedText3.join("")).toBe("Final ok");
    expect(reply3.thinking).toBe("step 1");
    expect(reply3.text).toBe("Final ok");

    // 4. Dynamically disable thinking without reloading the engine
    mode = "disabled";
    adapter.setEnableThinking(false);
    const reply4 = await adapter.send({
      system: "Be helpful",
      messages: [{ role: "user", parts: [{ text: "Hi" }] }],
    });
    expect(reply4.text).toBe("Hello there!");
    expect(reply4.thinking).toBeUndefined();
    expect(capturedRequests[3]?.extra_body).toEqual({ enable_thinking: false });
    expect(stripThinkTags("<think>abc</think>Final")).toBe("Final");
  });

  it("streams SSE reasoning_content, thinking, reasoning_details, inline <think>, and pre-opened </think>", async () => {
    const encoder = new TextEncoder();
    const makeSseFetch = (chunks: string[]): typeof fetch => {
      return (async () => {
        const stream = new ReadableStream({
          start(controller) {
            for (const c of chunks) {
              controller.enqueue(encoder.encode(c));
            }
            controller.close();
          },
        });
        return new Response(stream, {
          status: 200,
          headers: { "content-type": "text/event-stream" },
        });
      }) as typeof fetch;
    };

    // Case 1: delta.reasoning_content SSE chunks
    const adapter1 = createOpenAiAdapter({
      baseUrl: "https://api.example.com/v1",
      model: "deepseek-reasoner",
      fetch: makeSseFetch([
        'data: {"choices":[{"delta":{"reasoning_content":"Step 1: check. "}}]}\n\n',
        'data: {"choices":[{"delta":{"reasoning_content":"Step 2: verify."}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"Answer is 42."},"finish_reason":"stop"}]}\n\n',
        "data: [DONE]\n\n",
      ]),
    });

    const sseThink1: string[] = [];
    const sseText1: string[] = [];
    const store = new MemoryDocumentStore();
    const res1 = await askWithHarness({
      store,
      model: adapter1,
      documentIds: [],
      messages: [{ role: "user", text: "Solve it" }],
      onThinking: (d) => sseThink1.push(d),
      onText: (d) => sseText1.push(d),
    });

    expect(sseThink1.join("")).toBe("Step 1: check. Step 2: verify.");
    expect(res1.thinking).toBe("Step 1: check. Step 2: verify.");
    expect(sseText1.join("")).toBe("Answer is 42.");
    expect(res1.text).toBe("Answer is 42.");

    // Case 2: inline <think>...</think> split across SSE delta.content chunks
    const adapter2 = createOpenAiAdapter({
      baseUrl: "http://localhost:11434/v1",
      model: "qwen3.5:0.8b",
      fetch: makeSseFetch([
        'data: {"choices":[{"delta":{"content":"<thi"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"nk>plan A</th"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"ink>\\nDone!"}}]}\n\n',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
        "data: [DONE]\n\n",
      ]),
    });

    const sseThink2: string[] = [];
    const sseText2: string[] = [];
    const reply2 = await adapter2.send(
      { system: "Hi", messages: [{ role: "user", parts: [{ text: "Test" }] }] },
      { onThinking: (d) => sseThink2.push(d), onText: (d) => sseText2.push(d) },
    );

    expect(sseThink2.join("").trim()).toBe("plan A");
    expect(sseText2.join("")).toBe("Done!");
    expect(reply2.text).toBe("Done!");
    expect(reply2.thinking).toBe("plan A");

    // Case 3: Ollama delta.thinking and OpenRouter delta.reasoning_details
    const adapter3 = createOpenAiAdapter({
      baseUrl: "https://openrouter.ai/api/v1",
      model: "qwen/qwen3.5",
      fetch: makeSseFetch([
        'data: {"choices":[{"delta":{"thinking":"Check Hebrew prompt. "}}]}\n\n',
        'data: {"choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","text":"Respond politely."}]}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"שלום!"},"finish_reason":"stop"}]}\n\n',
        "data: [DONE]\n\n",
      ]),
    });

    const sseThink3: string[] = [];
    const sseText3: string[] = [];
    const reply3 = await adapter3.send(
      { system: "Hi", messages: [{ role: "user", parts: [{ text: "היי" }] }] },
      { onThinking: (d) => sseThink3.push(d), onText: (d) => sseText3.push(d) },
    );

    expect(sseThink3.join("")).toBe("Check Hebrew prompt. Respond politely.");
    expect(sseText3.join("")).toBe("שלום!");
    expect(reply3.thinking).toBe("Check Hebrew prompt. Respond politely.");
    expect(reply3.text).toBe("שלום!");

    // Case 4: Pre-opened SSE stream emitting closing </think> without opening <think>
    const adapter4 = createOpenAiAdapter({
      baseUrl: "http://localhost:8080/v1",
      model: "qwen3.5:0.8b",
      fetch: makeSseFetch([
        'data: {"choices":[{"delta":{"content":"internal reasoning</think>\\nFinal answer"}}]}\n\n',
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
        "data: [DONE]\n\n",
      ]),
    });

    const sseThink4: string[] = [];
    const reply4 = await adapter4.send(
      { system: "Hi", messages: [{ role: "user", parts: [{ text: "Test" }] }] },
      { onThinking: (d) => sseThink4.push(d), onText: () => {} },
    );

    expect(sseThink4.join("").trim()).toBe("internal reasoning");
    expect(reply4.thinking).toBe("internal reasoning");
    expect(reply4.text).toBe("Final answer");
  });
});

describe("WebLLM: thinking per request", () => {
  /** An engine that streams `pieces` (or returns them whole when not streaming) and keeps every request body. */
  const engineOf = (pieces: readonly string[], bodies: Array<Record<string, unknown>>): WebLlmEngineLike => ({
    chat: {
      completions: {
        async create(req: Record<string, unknown>) {
          bodies.push(req);
          if (!req.stream) return { choices: [{ message: { content: pieces.join("") }, finish_reason: "stop" }] };
          async function* gen() {
            for (const [i, content] of pieces.entries()) {
              yield { choices: [{ delta: { content }, finish_reason: i === pieces.length - 1 ? "stop" : null }] };
            }
          }
          return gen();
        },
      },
    },
  });
  const ask = (extra: Partial<ModelRequest> = {}): ModelRequest => ({
    system: "Be helpful",
    messages: [{ role: "user", parts: [{ text: "Hi" }] }],
    ...extra,
  });
  const QWEN = "Qwen3.5-0.8B-q4f16_1-MLC";
  const QWEN3 = "Qwen3-1.7B-q4f16_1-MLC";
  /** In web-llm's catalog, outside the ids the adapter sends enable_thinking to; its template lets it
   *  write <think> itself. */
  const R1 = "DeepSeek-R1-Distill-Qwen-7B-q4f16_1-MLC";
  const LOOP_NOTES = {
    finalAnswer: "Stop calling tools and answer.",
    emptyReply: "Your reply was empty.",
    malformedCall: "Your tool call was malformed.",
    noAnswerText: "Write your answer as text.",
  };

  it("sends the request's system text as it is, with no line about thinking", async () => {
    const bodies: Array<Record<string, unknown>> = [];
    const adapter = createWebLlmAdapter({ modelId: QWEN, engine: engineOf(["Hi!"], bodies) });
    await adapter.send(ask(), { onText: () => {} });
    await adapter.send(ask({ thinking: "off" }), { onText: () => {} });
    for (const body of bodies) {
      expect((body.messages as Array<{ role: string; content: string }>)[0]).toEqual({ role: "system", content: "Be helpful" });
    }
  });

  it("switches thinking off for a request with thinking off, and takes max_tokens from the request", async () => {
    // Thinking on: the template opens <think>, so a stream with no tags is thinking.
    const onBodies: Array<Record<string, unknown>> = [];
    const thinkingOn = createWebLlmAdapter({ modelId: QWEN, engine: engineOf(["Hello", " there!"], onBodies) });
    const onThinking: string[] = [];
    const onText: string[] = [];
    const on = await thinkingOn.send(ask({ maxOutputTokens: 321 }), {
      onThinking: (d) => onThinking.push(d),
      onText: (d) => onText.push(d),
    });
    expect(onThinking.join("")).toBe("Hello there!");
    expect(onText).toEqual([]);
    expect(on.thinking).toBe("Hello there!");
    expect(onBodies[0]).toMatchObject({ extra_body: { enable_thinking: true }, temperature: 0.7, max_tokens: 321 });

    // Thinking off: no <think> is opened, the stream is the answer, and the sampling is the one without thinking.
    const offBodies: Array<Record<string, unknown>> = [];
    const thinkingOff = createWebLlmAdapter({ modelId: QWEN, engine: engineOf(["Hello", " there!"], offBodies) });
    const offThinking: string[] = [];
    const offText: string[] = [];
    const off = await thinkingOff.send(ask({ thinking: "off", maxOutputTokens: 321 }), {
      onThinking: (d) => offThinking.push(d),
      onText: (d) => offText.push(d),
    });
    expect(offText.join("")).toBe("Hello there!");
    expect(offThinking).toEqual([]);
    expect(off.text).toBe("Hello there!");
    expect(off.thinking).toBeUndefined();
    expect(offBodies[0]).toMatchObject({ extra_body: { enable_thinking: false }, temperature: 0.6, max_tokens: 321 });

    // The same without streaming.
    const whole = await thinkingOff.send(ask({ thinking: "off" }));
    expect(whole.text).toBe("Hello there!");
    expect(whole.thinking).toBeUndefined();
    expect(offBodies[1]).toMatchObject({ stream: false, extra_body: { enable_thinking: false } });

    // A model that does not think gets no extra_body either way.
    const plainBodies: Array<Record<string, unknown>> = [];
    const plain = createWebLlmAdapter({ modelId: "gemma-2-2b-it-q4f16_1-MLC", engine: engineOf(["Hi!"], plainBodies) });
    await plain.send(ask({ thinking: "off", maxOutputTokens: 99 }), { onText: () => {} });
    expect(plainBodies[0]).not.toHaveProperty("extra_body");
    expect(plainBodies[0]?.max_tokens).toBe(99);
  });

  it("reports its maxOutputTokens option as the model's output limit", () => {
    expect(createWebLlmAdapter({ modelId: QWEN, maxOutputTokens: 600 }).capabilities.outputTokens).toBe(600);
    expect(createWebLlmAdapter({ modelId: QWEN }).capabilities.outputTokens).toBeUndefined();
  });

  it("says it switches thinking off only for the models it sends enable_thinking to", () => {
    expect(createWebLlmAdapter({ modelId: QWEN }).capabilities.switchesThinkingOff).toBe(true);
    expect(createWebLlmAdapter({ modelId: QWEN3 }).capabilities.switchesThinkingOff).toBe(true);
    expect(createWebLlmAdapter({ modelId: "gemma-2-2b-it-q4f16_1-MLC" }).capabilities.switchesThinkingOff).toBe(false);
    expect(createWebLlmAdapter({ modelId: R1 }).capabilities.switchesThinkingOff).toBe(false);
  });

  it("reports the thinking of a model it cannot switch off, on a request with thinking off too", async () => {
    // A model outside the thinking family whose template lets it open <think> itself.
    for (const extra of [{}, { thinking: "off" as const }]) {
      const bodies: Array<Record<string, unknown>> = [];
      const adapter = createWebLlmAdapter({ modelId: R1, engine: engineOf(["<think>I weigh the word.", "</think>", "An SLM is small."], bodies) });
      const thinking: string[] = [];
      const text: string[] = [];
      const reply = await adapter.send(ask(extra), { onThinking: (d) => thinking.push(d), onText: (d) => text.push(d) });
      expect(thinking.join("").trim(), JSON.stringify(extra)).toBe("I weigh the word.");
      expect(text.join("")).toBe("An SLM is small.");
      expect(reply).toMatchObject({ text: "An SLM is small.", thinking: "I weigh the word." });
      expect(bodies[0]).not.toHaveProperty("extra_body");
    }
  });

  it("keeps reasoning out of onThinking and the reply on a request with thinking off", async () => {
    // A thinking model's reasoning that the engine sends apart, as reasoning_content.
    const engine = (bodies: Array<Record<string, unknown>>): WebLlmEngineLike => ({
      chat: {
        completions: {
          async create(req: Record<string, unknown>) {
            bodies.push(req);
            async function* gen() {
              yield { choices: [{ delta: { reasoning_content: "I weigh the word. " }, finish_reason: null }] };
              yield { choices: [{ delta: { reasoning_content: "It is short." }, finish_reason: null }] };
              yield { choices: [{ delta: { content: "An SLM is small." }, finish_reason: "stop" }] };
            }
            return gen();
          },
        },
      },
    });
    // With thinking on, a model whose template does not open <think> (unlike Qwen 3.5's) reports it.
    for (const [modelId, extra, reported] of [
      [QWEN3, {}, "I weigh the word. It is short."],
      [QWEN3, { thinking: "off" }, undefined],
      [QWEN, { thinking: "off" }, undefined],
    ] as const) {
      const how = `${modelId} ${JSON.stringify(extra)}`;
      const adapter = createWebLlmAdapter({ modelId, engine: engine([]) });
      const thinking: string[] = [];
      const text: string[] = [];
      const reply = await adapter.send(ask(extra), { onThinking: (d) => thinking.push(d), onText: (d) => text.push(d) });
      expect(thinking.join(""), how).toBe(reported ?? "");
      expect(reply.thinking, how).toBe(reported);
      expect(text.join(""), how).toBe("An SLM is small.");
      expect(reply.text, how).toBe("An SLM is small.");
    }
  });

  it("is not stopped at a thinking budget, through the loop, when it cannot switch the model's thinking off", async () => {
    const thoughts = Array.from({ length: 300 }, (_, i) => `Thought ${i + 1}: item ${(i * 37) % 1000} is checked against rule ${i % 11}. `);
    const bodies: Array<Record<string, unknown>> = [];
    const adapter = createWebLlmAdapter({ modelId: R1, engine: engineOf(["<think>", ...thoughts, "</think>", "An SLM is a small language model."], bodies) });
    const events: string[] = [];
    const result = await createHarness({ model: adapter, system: "You answer questions.", notes: LOOP_NOTES }).ask({
      messages: [{ role: "user", text: "What is an SLM?" }],
      onEvent: (event) => events.push(event.type),
    });

    // Thinking past the budget it would have, had the adapter switched thinking off: no stop, no
    // answer step, one request.
    const snapshot = result.budgetSnapshots[0]!;
    expect("thinkingBudgetTokens" in snapshot).toBe(false);
    const output = snapshot.outputTokens!;
    expect(estimateTokens(result.thinking ?? "")).toBeGreaterThan(Math.min(Math.floor(output / 2), output - 512));
    expect(events).not.toContain("thinking_stopped");
    expect(bodies).toHaveLength(1);
    expect(result.text).toBe("An SLM is a small language model.");
    expect(result.answered).toBe(true);
  });

  it("gives the loop as its tool list exactly what it adds for tools, with prompt or native tools and either tool choice", async () => {
    const tool: ToolDeclaration = {
      name: "lookup",
      description: "Looks up a word.",
      parameters: { type: "object", properties: { word: { type: "string" } }, required: ["word"] },
    };
    const note = "Do not call any tools. Write your final grounded answer now with (filename Lnnn) citations.";
    for (const native of [false, true]) {
      const bodies: Array<Record<string, unknown>> = [];
      const adapter = createWebLlmAdapter({
        modelId: QWEN,
        engine: engineOf(["Hi!"], bodies),
        ...(native ? { nativeFunctionCallingModels: [QWEN] } : {}),
      });
      const write = adapter.capabilities.toolListText!;
      expect(write([], "auto")).toBe("");
      expect(write([], "none")).toBe("");
      for (const toolChoice of ["auto", "none"] as const) {
        const how = `${native ? "native" : "prompt"} tools, toolChoice ${toolChoice}`;
        const request = ask({ tools: [tool], toolChoice });
        bodies.length = 0;
        await adapter.send(request, { onText: () => {} });
        const body = bodies[0]!;
        const messages = body.messages as Array<{ role: string; content: string | null }>;
        // Everything it added: the tools field, then text after the system text and after the last
        // user message.
        const system = messages[0]?.role === "system" ? (messages[0].content ?? "") : "";
        const last = messages.at(-1)!;
        expect(last.role, how).toBe("user");
        expect(system.startsWith(request.system), how).toBe(true);
        expect(last.content?.startsWith("Hi"), how).toBe(true);
        const added = [
          body.tools === undefined ? "" : JSON.stringify(body.tools),
          system.slice(request.system.length),
          (last.content ?? "").slice("Hi".length),
        ].join("");
        expect(added, how).toBe(write([tool], toolChoice));
        expect(body.tool_choice, how).toBe(native ? toolChoice : undefined);
      }
      // What that is: the short list, or the declarations; and the note for an answer.
      const tools = JSON.stringify([{ type: "function", function: tool }]);
      if (native) {
        expect(write([tool], "auto")).toBe(tools);
        expect(write([tool], "none")).toBe(`${tools}\n\n${note}`);
      } else {
        const list = write([tool], "auto");
        expect(list.startsWith("\n\nAvailable tools:\n- lookup(word (string, required)): Looks up a word.")).toBe(true);
        expect(list.length).toBeLessThan(JSON.stringify([tool]).length * 2);
        expect(write([tool], "none")).toBe(`\n\n${note}`);
      }
    }
  });

  it("moves text after an early quoted </think> back to thinking: retracted first, then reported once", async () => {
    const log: Array<[string, string]> = [];
    const hooks = {
      onThinking: (d: string) => log.push(["thinking", d]),
      onText: (d: string) => log.push(["text", d]),
      onTextRetract: (d: string) => log.push(["retract", d]),
    };
    const adapter = createWebLlmAdapter({
      modelId: QWEN,
      engine: engineOf(
        ["The user asks about tags. I must not write </think> too early. ", "Then I answer.</think>", "Tags are closed by a slash."],
        [],
      ),
    });
    const reply = await adapter.send(ask(), hooks);
    expect(log).toEqual([
      ["thinking", "The user asks about tags. I must not write "],
      ["thinking", "\n\n"],
      ["text", "too early. "],
      ["text", "Then I answer."],
      ["retract", "too early. Then I answer."],
      ["thinking", "too early. Then I answer."],
      ["text", "Tags are closed by a slash."],
    ]);
    expect(reply.text).toBe("Tags are closed by a slash.");
    expect(reply.thinking).toBe("The user asks about tags. I must not write \n\ntoo early. Then I answer.");

    // With thinking off the text is still taken back, but not reported as thinking.
    log.length = 0;
    const off = createWebLlmAdapter({ modelId: QWEN, engine: engineOf(["Draft: </think>", "Answer."], []) });
    const offReply = await off.send(ask({ thinking: "off" }), hooks);
    expect(log).toEqual([
      ["text", "Draft: "],
      ["retract", "Draft: "],
      ["text", "Answer."],
    ]);
    expect(offReply.text).toBe("Answer.");
    expect(offReply.thinking).toBeUndefined();

    // A model that does not think takes nothing back.
    log.length = 0;
    const plain = createWebLlmAdapter({ modelId: "gemma-2-2b-it-q4f16_1-MLC", engine: engineOf(["a </think>", "b"], []) });
    await plain.send(ask(), hooks);
    expect(log.some(([kind]) => kind === "retract")).toBe(false);
  });
});

describe("Language-lock directive & multi-turn conversations", () => {
  it("detects Hebrew, English, Arabic, and leaves Chinese unlocked", () => {
    expect(detectLanguageDirective("היי אחי, זה עבד?")).toContain("Hebrew");
    expect(detectLanguageDirective("היי אחי, זה עבד?")).toContain("Never reply in Chinese");
    expect(detectLanguageDirective("What caused the outage?")).toContain("English");
    expect(detectLanguageDirective("مرحبا كيف حالك")).toContain("Arabic");
    expect(detectLanguageDirective("你好，请帮我分析日志")).toBe("");
  });

  it("omits document tools on 0-file prompts and streams non-tool replies live during phase='tools'", async () => {
    const store = new MemoryDocumentStore();
    let capturedReq: ModelRequest | undefined;
    const liveChunks: string[] = [];

    const streamingProbeModel: ModelAdapter = {
      id: "stream-probe",
      capabilities: { contextTokens: 4096, supportsTools: true, supportsStreaming: true },
      async send(req, hooks) {
        capturedReq = req;
        const parts = ["347 * 28 = 9716, ", "plus 156 = 9872."];
        for (const p of parts) {
          hooks?.onText?.(p);
        }
        return { text: parts.join(""), calls: [] };
      },
    };

    const res = await askWithHarness({
      store,
      model: streamingProbeModel,
      documentIds: [],
      extraTools: [createJsSandboxTool()],
      messages: [{ role: "user", text: "What is (347 * 28) + 156?" }],
      onText: (delta) => liveChunks.push(delta),
    });

    const toolNames = (capturedReq?.tools ?? []).map((t) => t.name);
    expect(toolNames).toEqual(["run_js_sandbox"]);
    expect(capturedReq?.system).not.toContain("(filename L123)");
    expect(liveChunks.join("")).toBe("347 * 28 = 9716, plus 156 = 9872.");
    expect(res.text).toBe("347 * 28 = 9716, plus 156 = 9872.");
  });

  it("strips malformed <tool_call> XML blocks and avoids TOOL_NAME / key* placeholders in compactToolBlock", async () => {
    const cleaned = parseToolCallsFromText(
      'התשובה היא 180.\n<tool_call>{"name": "TOOL_NAME", "arguments": {"code*: "15 * 12"}}</tool_call>\nבוצע.',
    );
    expect(cleaned.calls).toEqual([]);
    expect(cleaned.cleanedText).toBe("התשובה היא 180.\n\nבוצע.");

    let sentSystem = "";
    const probeEngine: WebLlmEngineLike = {
      chat: {
        completions: {
          async create(req: Record<string, unknown>) {
            const msgs = (req.messages as Array<{ role: string; content: string }>) ?? [];
            sentSystem = msgs.find((m) => m.role === "system")?.content ?? "";
            return { choices: [{ message: { content: "Done" }, finish_reason: "stop" }] };
          },
        },
      },
    };
    const adapter = createWebLlmAdapter({ modelId: "Qwen3.5-0.8B-q4f16_1-MLC", engine: probeEngine });
    await adapter.send({
      system: "Sys",
      tools: [createJsSandboxTool().declaration],
      messages: [{ role: "user", parts: [{ text: "15*12" }] }],
    });
    expect(sentSystem).not.toContain("TOOL_NAME");
    expect(sentSystem).not.toContain("code*");
    expect(sentSystem).toContain("run_js_sandbox(code (string, required))");
  });
});
