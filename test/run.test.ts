// From the Studio's test/run.test.ts (tiny-harness-studio at 12757f9): the cases that test only the harness.
import { describe, expect, it } from "vitest";
import { createOpenAiAdapter, listOpenAiModels, type TextRetractHooks } from "../src/adapters/openai.js";
import type { ModelRequest, SendHooks } from "../src/harness/types.js";

// ---------------------------------------------------------------------------
// Fixture helpers (real HarnessEvent / AskResult shapes, fixed timestamps)
// ---------------------------------------------------------------------------

function sseFetch(chunks: string[]): typeof fetch {
  const encoder = new TextEncoder();
  return (async () =>
    new Response(
      new ReadableStream<Uint8Array>({
        start(controller) {
          for (const c of chunks) controller.enqueue(encoder.encode(c));
          controller.close();
        },
      }),
      { status: 200, headers: { "content-type": "text/event-stream" } },
    )) as typeof fetch;
}

const REQUEST: ModelRequest = { system: "sys", messages: [{ role: "user", parts: [{ text: "hi" }] }] };

// ---------------------------------------------------------------------------
// OpenAI adapter: retraction hook and model listing codes
// ---------------------------------------------------------------------------

describe("OpenAI adapter: implicit </think> retraction", () => {
  const chunks = [
    'data: {"choices":[{"delta":{"content":"Plan: be brief. "}}]}\n\n',
    'data: {"choices":[{"delta":{"content":"Say hi.</think>\\nHi!"}}]}\n\n',
    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
    "data: [DONE]\n\n",
  ];

  function recordingHooks(calls: string[]): SendHooks & TextRetractHooks {
    return {
      onText: (d) => calls.push(`text:${d}`),
      onThinking: (d) => calls.push(`thinking:${d}`),
      onTextRetract: (d) => calls.push(`retract:${d}`),
    };
  }

  it("retracts streamed text before sending it once as reasoning", async () => {
    const adapter = createOpenAiAdapter({ baseUrl: "http://localhost:8080/v1", model: "qwen3.5:0.8b", fetch: sseFetch(chunks) });
    const calls: string[] = [];
    const reply = await adapter.send(REQUEST, recordingHooks(calls));
    expect(calls).toEqual([
      "text:Plan: be brief. ",
      "text:Say hi.",
      "retract:Plan: be brief. Say hi.",
      "thinking:Plan: be brief. Say hi.",
      "text:Hi!",
    ]);
    expect(reply.text).toBe("Hi!");
    expect(reply.thinking).toBe("Plan: be brief. Say hi.");
  });

  it("still retracts (but sends no reasoning) when thinking is disabled", async () => {
    const adapter = createOpenAiAdapter({
      baseUrl: "http://localhost:8080/v1",
      model: "qwen3.5:0.8b",
      enableThinking: false,
      fetch: sseFetch(chunks),
    });
    const calls: string[] = [];
    const reply = await adapter.send(REQUEST, recordingHooks(calls));
    expect(calls).toEqual(["text:Plan: be brief. ", "text:Say hi.", "retract:Plan: be brief. Say hi.", "text:Hi!"]);
    expect(reply.text).toBe("Hi!");
  });
});

describe("listOpenAiModels", () => {
  const respond =
    (body: string, init: ResponseInit = { status: 200 }): typeof fetch =>
    (async () => new Response(body, init)) as typeof fetch;

  it("lists, sorts and de-duplicates ids (OpenAI data[] and Ollama models[]); an empty list is ok", async () => {
    let seenUrl = "";
    let seenAuth: string | undefined;
    const fetchImpl = (async (input: RequestInfo | URL, init?: RequestInit) => {
      seenUrl = String(input);
      seenAuth = (init?.headers as Record<string, string> | undefined)?.Authorization;
      return new Response(JSON.stringify({ data: [{ id: "qwen3.5:2b" }, { id: "llama3.2" }, { id: "qwen3.5:2b" }] }), {
        status: 200,
      });
    }) as typeof fetch;
    await expect(listOpenAiModels({ baseUrl: "http://localhost:11434/v1/", apiKey: " test-key ", fetchImpl })).resolves.toEqual({
      ok: true,
      models: ["llama3.2", "qwen3.5:2b"],
    });
    expect(seenUrl).toBe("http://localhost:11434/v1/models");
    expect(seenAuth).toBe("Bearer test-key");
    await expect(
      listOpenAiModels({
        baseUrl: "http://x",
        fetchImpl: respond(JSON.stringify({ models: [{ name: "gemma3" }, { model: "phi4" }, "tiny"] })),
      }),
    ).resolves.toEqual({ ok: true, models: ["gemma3", "phi4", "tiny"] });
    await expect(listOpenAiModels({ baseUrl: "http://x", fetchImpl: respond('{"data":[]}') })).resolves.toEqual({
      ok: true,
      models: [],
    });
  });

  it("returns a code and the raw detail instead of throwing", async () => {
    await expect(listOpenAiModels({ baseUrl: "  " })).resolves.toMatchObject({ ok: false, code: "missing-url", models: [] });

    const offline = await listOpenAiModels({
      baseUrl: "http://localhost:1234/v1",
      fetchImpl: (async () => {
        throw new TypeError("Failed to fetch");
      }) as typeof fetch,
    });
    expect(offline).toMatchObject({ ok: false, code: "unreachable", models: [] });
    expect(offline.ok ? "" : offline.error).toContain("Failed to fetch");

    const status = (code: number, statusText: string, body = '{"error":"nope"}') =>
      listOpenAiModels({ baseUrl: "http://x/v1", fetchImpl: respond(body, { status: code, statusText }) });
    await expect(status(401, "Unauthorized")).resolves.toEqual({
      ok: false,
      models: [],
      code: "unauthorized",
      status: 401,
      error: 'HTTP 401 Unauthorized: {"error":"nope"}',
    });
    await expect(status(403, "Forbidden")).resolves.toMatchObject({ code: "unauthorized", status: 403 });
    await expect(status(404, "Not Found")).resolves.toMatchObject({ code: "not-found", status: 404 });
    await expect(status(500, "Internal Server Error", "")).resolves.toEqual({
      ok: false,
      models: [],
      code: "http",
      status: 500,
      error: "HTTP 500 Internal Server Error",
    });
    await expect(listOpenAiModels({ baseUrl: "http://x/v1", fetchImpl: respond("<html>Welcome</html>") })).resolves.toMatchObject({
      ok: false,
      code: "bad-response",
      status: 200,
    });
    await expect(listOpenAiModels({ baseUrl: "http://x/v1", fetchImpl: respond('{"object":"list"}') })).resolves.toMatchObject({
      ok: false,
      code: "bad-response",
    });
  });

  it("times out, and honours the caller's abort signal", async () => {
    const hang = ((_input: RequestInfo | URL, init?: RequestInit) =>
      new Promise<Response>((_resolve, reject) => {
        const signal = init?.signal;
        const fail = () => reject(new DOMException("The operation was aborted.", "AbortError"));
        if (signal?.aborted) fail();
        else signal?.addEventListener("abort", fail, { once: true });
      })) as typeof fetch;
    await expect(listOpenAiModels({ baseUrl: "http://10.0.0.9:8080/v1", timeoutMs: 20, fetchImpl: hang })).resolves.toEqual({
      ok: false,
      models: [],
      code: "timeout",
      error: "No answer from http://10.0.0.9:8080/v1 within 20 ms.",
    });
    const controller = new AbortController();
    controller.abort();
    const aborted = await listOpenAiModels({ baseUrl: "http://x/v1", signal: controller.signal, fetchImpl: hang });
    expect(aborted).toMatchObject({ ok: false, code: "timeout" });
    expect(aborted.ok ? "" : aborted.error).toMatch(/aborted/);
  });
});
