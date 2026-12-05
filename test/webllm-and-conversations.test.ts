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
  detectLanguageDirective,
  MemoryDocumentStore,
  parseToolCallsFromText,
  type ModelAdapter,
  type ModelRequest,
} from "../src/harness/index.js";
import { createJsSandboxTool } from "../src/sandbox/index.js";

describe("WebLLM model catalog & worker freeze guards", () => {
  it("verifies every preset ID exists verbatim in @mlc-ai/web-llm prebuiltAppConfig", () => {
    const catalogIds = new Set(prebuiltAppConfig.model_list.map((m) => m.model_id));
    expect(catalogIds.has(DEFAULT_WEBLLM_MODEL)).toBe(true);
    expect(DEFAULT_WEBLLM_MODEL).toBe("gemma-2-2b-it-q4f16_1-MLC");

    const presetIds = new Set(WEBLLM_PRESETS.map((p) => p.id));
    expect(presetIds.has("Qwen3.5-0.8B-q4f16_1-MLC")).toBe(true);
    expect(presetIds.has("Qwen3.5-0.8B-q4f32_1-MLC")).toBe(true);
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
