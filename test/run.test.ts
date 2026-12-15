// From the Studio's test/run.test.ts (tiny-harness-studio at 12757f9): the cases that test only the harness.
import { describe, expect, it } from "vitest";
import { createOpenAiAdapter, listOpenAiModels, type TextRetractHooks } from "../src/adapters/openai.js";
import { createHarness, type ModelAdapter, type ModelRequest, type Plugin, type SendHooks } from "../src/index.js";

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

describe("OpenAI adapter: fields a server refuses", () => {
  const ANSWER = [
    'data: {"choices":[{"delta":{"content":"Hi!"}}]}\n\n',
    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
  ];
  const USAGE = 'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n';

  /** An HTTP error in OpenAI's shape, `{ error: { message } }`. */
  const errorResponse = (message: string, status = 400) =>
    new Response(JSON.stringify({ error: { message } }), { status, headers: { "content-type": "application/json" } });

  /** How a server refuses a body: a message, as an HTTP 400 in OpenAI's shape, or a status and the whole JSON body. */
  type Refusal = string | { status: number; body: unknown };

  /** A server that refuses each body `refuse` gives a refusal for, and answers the others with "Hi!":
   *  streamed when the body asks for a stream (with usage when it has stream_options), whole when not. */
  function refusingFetch(refuse: (body: Record<string, unknown>) => Refusal | undefined) {
    const bodies: Array<Record<string, unknown>> = [];
    const fetchImpl = (async (url: string | URL | Request, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
      bodies.push(body);
      const refusal = refuse(body);
      if (typeof refusal === "string") return errorResponse(refusal);
      if (refusal !== undefined) {
        return new Response(JSON.stringify(refusal.body), { status: refusal.status, headers: { "content-type": "application/json" } });
      }
      if (body.stream !== true) {
        return new Response(JSON.stringify({ choices: [{ message: { role: "assistant", content: "Hi!" }, finish_reason: "stop" }] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return sseFetch([...ANSWER, ...("stream_options" in body ? [USAGE] : []), "data: [DONE]\n\n"])(url, init);
    }) as typeof fetch;
    return { bodies, fetchImpl };
  }

  const LIMITED: ModelRequest = { ...REQUEST, maxOutputTokens: 30_000 };
  const STREAMED: SendHooks = { onText: () => undefined };
  const adapterOf = (fetchImpl: typeof fetch): ModelAdapter =>
    createOpenAiAdapter({ baseUrl: "http://localhost:8080/v1", model: "m", fetch: fetchImpl });
  const send = (adapter: ModelAdapter, maxOutputTokens: number) => adapter.send({ ...REQUEST, maxOutputTokens }, STREAMED);
  const generate = (adapter: ModelAdapter, maxOutputTokens: number, signal?: AbortSignal) =>
    adapter.generateText!({ system: "", prompt: "Search the web first?", maxOutputTokens, ...(signal ? { signal } : {}) });
  const maxTokensOf = (bodies: Array<Record<string, unknown>>) => bodies.map((body) => body.max_tokens);
  /** A server whose model writes at most 16,384 tokens, and refuses a max_tokens over that. */
  const over16k = (body: Record<string, unknown>): Refusal | undefined =>
    typeof body.max_tokens === "number" && body.max_tokens > 16_384
      ? `max_tokens is too large: ${body.max_tokens}. This model supports at most 16384 completion tokens, whereas you provided ${body.max_tokens}.`
      : undefined;

  it("sends a refused request once more without max_tokens, with stream_options still in it", async () => {
    const refusals: Refusal[] = [
      "max_tokens is too large: 30000. This model supports at most 16384 completion tokens, whereas you provided 30000.",
      "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
      "This model's maximum context length is 32768 tokens. However, you requested 30500 tokens (500 in the messages, 30000 in the completion).",
      "`inputs` tokens + `max_new_tokens` must be <= 32768. Given: 500 `inputs` tokens and 30000 `max_new_tokens`",
      // TGI: an HTTP 422 whose error is the message itself.
      {
        status: 422,
        body: {
          error: "Input validation error: `inputs` tokens + `max_new_tokens` must be <= 4096. Given: 500 `inputs` tokens and 30000 `max_new_tokens`",
          error_type: "validation",
        },
      },
      // No field named, only "… in the output".
      "This endpoint's maximum context length is 16384 tokens. However, you requested about 30500 tokens (500 of text input, 30000 in the output).",
      "MAX_TOKENS IS TOO LARGE",
      "max_completion_tokens is too large: 30000. This model supports at most 16384 completion tokens, whereas you provided 30000.",
      // Google: the error comes in an array, and the field is maxOutputTokens or max_output_tokens.
      {
        status: 400,
        body: [
          {
            error: {
              code: 400,
              message:
                "Unable to submit request because it has a maxOutputTokens value of 30000 but the supported range is from 1 (inclusive) to 8193 (exclusive). Update the value and try again.",
              status: "INVALID_ARGUMENT",
            },
          },
        ],
      },
      {
        status: 400,
        body: [{ error: { code: 400, message: "* GenerateContentRequest.generation_config.max_output_tokens: must be at most 8192.", status: "INVALID_ARGUMENT" } }],
      },
    ];
    for (const refusal of refusals) {
      const label = typeof refusal === "string" ? refusal : JSON.stringify(refusal.body);
      const { bodies, fetchImpl } = refusingFetch((body) => ("max_tokens" in body ? refusal : undefined));
      const adapter = createOpenAiAdapter({ baseUrl: "http://localhost:8080/v1", model: "m", fetch: fetchImpl });
      const reply = await adapter.send(LIMITED, { onText: () => undefined });
      expect(reply.text, label).toBe("Hi!");
      // The retry keeps stream_options, and so the usage at the end of the stream.
      expect(bodies.map((body) => [body.max_tokens, "stream_options" in body]), label).toEqual([
        [30_000, true],
        [undefined, true],
      ]);
      expect(reply.usage, label).toEqual({ inputTokens: 5, outputTokens: 2 });

      // A later request that asks for as much goes without it.
      await adapter.send(LIMITED, { onText: () => undefined });
      expect(bodies.map((body) => body.max_tokens), label).toEqual([30_000, undefined, undefined]);
    }
  });

  it("refuses stream_options, then max_tokens: one retry for each", async () => {
    const { bodies, fetchImpl } = refusingFetch((body) =>
      "stream_options" in body ? "Unknown field: stream_options" : "max_tokens" in body ? "max_tokens is too large" : undefined,
    );
    const adapter = createOpenAiAdapter({ baseUrl: "http://localhost:8080/v1", model: "m", fetch: fetchImpl });
    const reply = await adapter.send(LIMITED, { onText: () => undefined });
    expect(reply.text).toBe("Hi!");
    expect(bodies.map((body) => ["stream_options" in body, body.max_tokens])).toEqual([
      [true, 30_000],
      [false, 30_000],
      [false, undefined],
    ]);

    // The other way round, max_tokens first: what went through without it is learned all the same.
    const reverse = refusingFetch((body) =>
      "max_tokens" in body ? "max_tokens is too large" : "stream_options" in body ? "Unknown field: stream_options" : undefined,
    );
    const second = adapterOf(reverse.fetchImpl);
    await send(second, 30_000);
    await send(second, 30_000);
    expect(reverse.bodies.map((body) => ["stream_options" in body, body.max_tokens])).toEqual([
      [true, 30_000],
      [true, undefined],
      [false, undefined],
      [false, undefined],
    ]);
  });

  it("throws a refusal with any other status after one request, though it names max_tokens", async () => {
    for (const status of [429, 500]) {
      const { bodies, fetchImpl } = refusingFetch(() => ({ status, body: { error: { message: "max_tokens is too large" } } }));
      const adapter = adapterOf(fetchImpl);
      await expect(send(adapter, 30_000), String(status)).rejects.toMatchObject({ status, message: "max_tokens is too large" });
      await expect(generate(adapter, 30_000), String(status)).rejects.toMatchObject({ status, message: "max_tokens is too large" });
      expect(maxTokensOf(bodies), String(status)).toEqual([30_000, 30_000]);
    }
  });

  it("throws any other refusal, and one that comes again without the field", async () => {
    const other = refusingFetch(() => "Invalid value for temperature");
    const adapter = createOpenAiAdapter({ baseUrl: "http://localhost:8080/v1", model: "m", fetch: other.fetchImpl });
    await expect(adapter.send(LIMITED, { onText: () => undefined })).rejects.toThrow("Invalid value for temperature");
    expect(other.bodies).toHaveLength(1);

    // A prompt over the window alone is refused again without max_tokens: the second refusal is thrown.
    const overflow = refusingFetch(() => "This model's maximum context length is 4096 tokens. However, you requested 9000 tokens (5000 in the messages, 4000 in the completion).");
    const second = createOpenAiAdapter({ baseUrl: "http://localhost:8080/v1", model: "m", fetch: overflow.fetchImpl });
    await expect(second.send(LIMITED, { onText: () => undefined })).rejects.toThrow("maximum context length");
    expect(overflow.bodies.map((body) => body.max_tokens)).toEqual([30_000, undefined]);

    // A request without maxOutputTokens has nothing to leave out.
    const plain = refusingFetch(() => "max_tokens must be set");
    const third = createOpenAiAdapter({ baseUrl: "http://localhost:8080/v1", model: "m", fetch: plain.fetchImpl });
    await expect(third.send(REQUEST, { onText: () => undefined })).rejects.toThrow("max_tokens must be set");
    expect(plain.bodies).toHaveLength(1);
  });

  it("leaves max_tokens out of a request that asks for as much as a refused value or more, and sends a smaller one", async () => {
    const { bodies, fetchImpl } = refusingFetch(over16k);
    const adapter = adapterOf(fetchImpl);
    await send(adapter, 30_000); // refused, then taken without max_tokens
    await send(adapter, 30_000);
    await send(adapter, 40_000);
    await generate(adapter, 30_000);
    await send(adapter, 20_000); // smaller, so sent: refused, then taken without max_tokens
    await send(adapter, 25_000);
    await generate(adapter, 20_000);
    await send(adapter, 16_000);
    await generate(adapter, 2_048);
    expect(maxTokensOf(bodies)).toEqual([
      30_000,
      undefined,
      undefined,
      undefined,
      undefined,
      20_000,
      undefined,
      undefined,
      undefined,
      16_000,
      2_048,
    ]);
  });

  it("keeps the smallest refused value when requests overlap", async () => {
    // generateText calls overlap (the whole-file tools make up to 4 at a time). A's retry goes through
    // only after B, which asked for less, has gone through without max_tokens.
    let releaseA = () => {};
    const heldA = new Promise<void>((resolve) => {
      releaseA = resolve;
    });
    const { bodies, fetchImpl } = refusingFetch(over16k);
    const holding = (async (url: string | URL | Request, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body)) as { messages: Array<{ content: string }> };
      if (body.messages[0]?.content === "A" && !over16k(body)) await heldA;
      return fetchImpl(url, init);
    }) as typeof fetch;
    const adapter = adapterOf(holding);
    const a = adapter.generateText!({ system: "", prompt: "A", maxOutputTokens: 30_000 });
    const b = adapter.generateText!({ system: "", prompt: "B", maxOutputTokens: 20_000 });
    await b;
    releaseA();
    await a;
    expect(maxTokensOf(bodies).sort()).toEqual([20_000, 30_000, undefined, undefined]);

    await generate(adapter, 25_000);
    expect(maxTokensOf(bodies.slice(4))).toEqual([undefined]);
  });

  it("learns, after a few refused values, that a server refuses the field itself", async () => {
    const { bodies, fetchImpl } = refusingFetch((body) =>
      "max_tokens" in body
        ? "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead."
        : undefined,
    );
    const adapter = adapterOf(fetchImpl);
    await send(adapter, 30_000);
    await send(adapter, 20_000);
    // generateText's own request is sent once more without max_tokens too.
    await expect(generate(adapter, 48)).resolves.toBe("Hi!");
    await send(adapter, 20_000);
    await generate(adapter, 48);
    await generate(adapter, 2_048);
    expect(maxTokensOf(bodies)).toEqual([30_000, undefined, 20_000, undefined, 48, undefined, undefined, undefined, undefined]);
  });

  it("throws the error of a retry that is refused too, as the context overflow it is, and learns nothing", async () => {
    // A vLLM-like server with a 4,096-token window: a prompt over it is refused "… in the completion"
    // with max_tokens, and in other words without it.
    let promptTokens = 4_575;
    const { bodies, fetchImpl } = refusingFetch((body) => {
      if (typeof body.max_tokens === "number") {
        const requested = promptTokens + body.max_tokens;
        return requested > 4_096
          ? `This model's maximum context length is 4096 tokens. However, you requested ${requested} tokens (${promptTokens} in the messages, ${body.max_tokens} in the completion). Please reduce the length of the messages or completion.`
          : undefined;
      }
      return promptTokens > 4_096
        ? `This model's maximum context length is 4096 tokens. However, your messages resulted in ${promptTokens} tokens. Please reduce the length of the messages.`
        : undefined;
    });
    const adapter = adapterOf(fetchImpl);
    const overflow = {
      message:
        "This model's maximum context length is 4096 tokens. However, your messages resulted in 4575 tokens. Please reduce the length of the messages.",
      status: 400,
      kind: "context_overflow",
      limitTokens: 4_096,
      requestedTokens: 4_575,
    };
    await expect(send(adapter, 1_584)).rejects.toMatchObject(overflow);
    await expect(generate(adapter, 1_584)).rejects.toMatchObject(overflow);
    expect(maxTokensOf(bodies)).toEqual([1_584, undefined, 1_584, undefined]);

    // The loop masks older tool results, and the prompt fits: max_tokens still goes out.
    promptTokens = 2_400;
    await send(adapter, 1_584);
    await generate(adapter, 1_584);
    expect(maxTokensOf(bodies).slice(4)).toEqual([1_584, 1_584]);
  });

  it("keeps generateText's own cap after the server refused a larger value", async () => {
    const { bodies, fetchImpl } = refusingFetch(over16k);
    const adapter = adapterOf(fetchImpl);
    await send(adapter, 30_000);
    // The web search decision's 48 tokens, and the 2,048 of a part note of the whole-file tools.
    await expect(generate(adapter, 48)).resolves.toBe("Hi!");
    await expect(generate(adapter, 2_048)).resolves.toBe("Hi!");
    expect(maxTokensOf(bodies)).toEqual([30_000, undefined, 48, 2_048]);
  });

  it("does not send an aborted request again, and a retry ends when the caller aborts", async () => {
    const stopped = () => new DOMException("Stopped by the test.", "AbortError");
    for (const call of ["send", "generateText"] as const) {
      const run = (adapter: ModelAdapter, signal: AbortSignal) =>
        call === "send" ? adapter.send(LIMITED, { ...STREAMED, signal }) : generate(adapter, 30_000, signal);

      // The caller aborts while the request without max_tokens is on its way: the call ends, and no
      // request follows.
      const during = new AbortController();
      const duringBodies: Array<Record<string, unknown>> = [];
      const hanging = (async (_url: string | URL | Request, init?: RequestInit) => {
        duringBodies.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
        if (init?.signal?.aborted) throw init.signal.reason;
        if (duringBodies.length === 1) return errorResponse("max_tokens is too large");
        return new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => reject(init.signal?.reason), { once: true });
          during.abort(stopped());
        });
      }) as typeof fetch;
      await expect(run(adapterOf(hanging), during.signal), call).rejects.toThrow("Stopped by the test.");
      expect(maxTokensOf(duringBodies), call).toEqual([30_000, undefined]);

      // The caller aborts as the refusal comes back: the request is not sent again, and the abort is
      // thrown, not the refusal.
      const before = new AbortController();
      const beforeBodies: Array<Record<string, unknown>> = [];
      const refusing = (async (_url: string | URL | Request, init?: RequestInit) => {
        beforeBodies.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
        if (init?.signal?.aborted) throw init.signal.reason;
        before.abort(stopped());
        return errorResponse("max_tokens is too large");
      }) as typeof fetch;
      await expect(run(adapterOf(refusing), before.signal), call).rejects.toThrow("Stopped by the test.");
      expect(maxTokensOf(beforeBodies), call).toEqual([30_000]);
    }
  });

  it("does not send a request refused for stream_options again once the caller aborted, and leaves stream_options out after", async () => {
    const caller = new AbortController();
    const { bodies, fetchImpl } = refusingFetch((body) => {
      if (!("stream_options" in body)) return undefined;
      caller.abort(new DOMException("Stopped by the test.", "AbortError"));
      return "Unknown field: stream_options";
    });
    const adapter = adapterOf(fetchImpl);
    await expect(adapter.send(LIMITED, { ...STREAMED, signal: caller.signal })).rejects.toThrow("Stopped by the test.");
    await send(adapter, 30_000);
    expect(bodies.map((body) => ["stream_options" in body, body.max_tokens])).toEqual([
      [true, 30_000],
      [false, 30_000],
    ]);
  });

  it("ends a question stopped as a refusal comes back with the stop, though a tool ran", async () => {
    // Were the refusal thrown, the loop would take it for a failed request: once a tool has run, it
    // ends the question with a partial result and an error event, not with the stop.
    const question = new AbortController();
    const glossary: Plugin = {
      name: "glossary",
      start: () => ({
        tools: [
          {
            declaration: { name: "lookup", description: "Looks up a word.", parameters: { type: "object", properties: {} } },
            execute: async () => ({ meaning: "a small language model" }),
          },
        ],
      }),
    };
    const bodies: Array<Record<string, unknown>> = [];
    const fetchImpl = (async (_url: string | URL | Request, init?: RequestInit) => {
      if (init?.signal?.aborted) throw init.signal.reason;
      bodies.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
      if (bodies.length === 1) {
        const call = { id: "call_1", type: "function", function: { name: "lookup", arguments: "{}" } };
        const message = { role: "assistant", content: null, tool_calls: [call] };
        return new Response(JSON.stringify({ choices: [{ message, finish_reason: "tool_calls" }] }), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      question.abort(new DOMException("Stopped by the user.", "AbortError"));
      return errorResponse("max_tokens is too large");
    }) as typeof fetch;
    const model = createOpenAiAdapter({ baseUrl: "http://localhost:8080/v1", model: "m", stream: false, fetch: fetchImpl });
    const notes = {
      finalAnswer: "Answer now.",
      emptyReply: "Your reply was empty.",
      malformedCall: "Your call was malformed.",
      noAnswerText: "Write your answer.",
    };
    const harness = createHarness({ model, plugins: [glossary], system: "You answer questions.", notes });
    await expect(harness.ask({ messages: [{ role: "user", text: "What is an SLM?" }], signal: question.signal })).rejects.toThrow(
      "Stopped by the user.",
    );
    expect(bodies).toHaveLength(2);
  });

  it("does not claim to switch thinking off", () => {
    const adapter = createOpenAiAdapter({ baseUrl: "http://localhost:8080/v1", model: "m" });
    expect(adapter.capabilities.switchesThinkingOff).toBeUndefined();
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
