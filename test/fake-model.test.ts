// fakeModel, switch by switch: what it streams, how it splits thinking from text, how it writes calls,
// which number and language it answers with, and when it stops.
import { describe, expect, it } from "vitest";
import { REPLY_TOKENS, estimateMessageTokens, estimateSystemTokens } from "../src/core/harness.js";
import {
  estimateTokens,
  parseToolCallsFromText,
  type ModelMessage,
  type ModelRequest,
  type ModelToolRound,
  type SendHooks,
  type ToolDeclaration,
  type ToolResult,
} from "../src/index.js";
import { fakeBehaviors, fakeModel, type FakeBehavior, type FakePlan } from "../src/testing/index.js";

const ANSWER = "Twelve pens make four packs.";
const plain: FakePlan = { answer: () => ANSWER };

const CALL = { name: "lookup", args: { word: "SLM", limit: 2, exact: true, tags: ["x", "y"], filter: { op: "=", value: null } } };
const caller: FakePlan = { call: CALL, answer: () => ANSWER };
const lookup: ToolDeclaration = {
  name: "lookup",
  description: "Looks up a word.",
  parameters: { type: "object", properties: { word: { type: "string" } } },
};

const user = (...texts: string[]): ModelMessage => ({ role: "user", parts: texts.map((text) => ({ text })) });
const request = (more: Partial<ModelRequest> = {}): ModelRequest => ({
  system: "You are a helpful assistant. Answer briefly.",
  messages: [user("How many packs do 12 pens make?")],
  ...more,
});
const withTools = (more: Partial<ModelRequest> = {}): ModelRequest => request({ tools: [lookup], toolChoice: "auto", ...more });
const round = (result: ToolResult): ModelToolRound => ({
  role: "tools",
  calls: [{ id: "c1", name: "lookup", args: {} }],
  answers: [{ call: { id: "c1", name: "lookup", args: {} }, result }],
});

/** Every hook call, in order, as "text:…", "thinking:…" or "retract:…". */
function recorder() {
  const calls: string[] = [];
  const hooks: SendHooks = {
    onText: (delta) => calls.push(`text:${delta}`),
    onThinking: (delta) => calls.push(`thinking:${delta}`),
    onTextRetract: (text) => calls.push(`retract:${text}`),
  };
  const joined = (kind: "text" | "thinking", from = 0) =>
    calls
      .slice(from)
      .filter((call) => call.startsWith(`${kind}:`))
      .map((call) => call.slice(kind.length + 1))
      .join("");
  return { calls, hooks, joined };
}

describe("fakeModel: streaming", () => {
  it("streams its output in chunks of chunkCharacters and keeps a copy of every request", async () => {
    const fake = fakeModel({ plan: plain, chunkCharacters: 5 });
    const given = request();
    const seen = recorder();
    const reply = await fake.send(given, seen.hooks);

    expect(seen.calls).toEqual(["text:Twelv", "text:e pen", "text:s mak", "text:e fou", "text:r pac", "text:ks."]);
    expect(reply).toEqual({
      text: ANSWER,
      calls: [],
      finish: "complete",
      finishReason: "stop",
      usage: { inputTokens: expect.any(Number), outputTokens: estimateTokens(ANSWER) },
    });
    given.messages.push(user("Later."));
    expect(fake.requests).toEqual([request()]);
  });

  it("has the given id and window, else \"fake\" and 8,192 tokens", () => {
    expect(fakeModel({ plan: plain })).toMatchObject({
      id: "fake",
      capabilities: { contextTokens: 8_192, supportsTools: true, supportsStreaming: true },
      requests: [],
    });
    expect(fakeModel({ plan: plain, id: "tiny", contextTokens: 4_096 })).toMatchObject({
      id: "tiny",
      capabilities: { contextTokens: 4_096 },
    });
  });

  it("says it switches thinking off unless it ignores thinking off", () => {
    expect(fakeModel({ plan: plain }).capabilities.switchesThinkingOff).toBe(true);
    expect(fakeModel({ plan: plain, behavior: { ignoresThinkingOff: true } }).capabilities.switchesThinkingOff).toBe(false);
  });

  it("yields between chunks, so work a hook schedules runs before the next chunk", async () => {
    const order: string[] = [];
    await fakeModel({ plan: plain, chunkCharacters: 10 }).send(request(), {
      onText: (delta) => {
        order.push(delta);
        queueMicrotask(() => order.push("tick"));
      },
    });
    expect(order).toEqual(["Twelve pen", "tick", "s make fou", "tick", "r packs.", "tick"]);
  });

  it("never splits a character in two", async () => {
    const seen = recorder();
    await fakeModel({ plan: { answer: () => "ok 👍 done" }, chunkCharacters: 4 }).send(request(), seen.hooks);
    expect(seen.calls).toEqual(["text:ok 👍", "text: don", "text:e"]);
  });

  it("reports the request (tool list included) and its raw output in tokens", async () => {
    const given = withTools({ messages: [user("--- a file ---", "How many?"), round({ total: 42 })] });
    const reply = await fakeModel({ behavior: { thinking: "short" }, plan: plain }).send(given);
    const messages = given.messages.reduce((sum, message) => sum + estimateMessageTokens(message), 0);
    expect(reply.usage).toEqual({
      inputTokens: estimateSystemTokens(given.system) + REPLY_TOKENS + messages + estimateTokens(JSON.stringify(given.tools)),
      outputTokens: estimateTokens(`<think>${reply.thinking}</think>${ANSWER}`),
    });
  });

  it("refuses counts that would let it stream for ever", async () => {
    expect(() => fakeModel({ plan: plain, chunkCharacters: 0 })).toThrow(/chunkCharacters/);
    expect(() => fakeModel({ plan: plain, maxTokens: Number.POSITIVE_INFINITY })).toThrow(/maxTokens/);
    await expect(fakeModel({ plan: plain }).send(request({ maxOutputTokens: Number.NaN }))).rejects.toThrow(/maxOutputTokens/);
  });
});

describe("fakeModel: thinking", () => {
  it("\"short\": a few sentences of thinking, </think>, then the answer as text", async () => {
    const seen = recorder();
    const reply = await fakeModel({ behavior: { thinking: "short" }, plan: plain }).send(request(), seen.hooks);
    const kinds = seen.calls.map((call) => call.slice(0, call.indexOf(":")));

    expect(kinds.indexOf("text")).toBeGreaterThan(kinds.lastIndexOf("thinking"));
    expect(seen.calls[0]).toBe("thinking:T"); // "<think>" took 7 of the first 8 characters
    expect(seen.joined("text")).toBe(ANSWER);
    expect(reply.text).toBe(ANSWER);
    expect(reply.thinking).toBe(seen.joined("thinking").trim());
    expect(reply.thinking?.split(/(?<=\.) /).length).toBeGreaterThan(1);
    expect(seen.calls.join("")).not.toMatch(/<\/?think>/);
  });

  it("opensThinking: the reply starts inside thinking with no <think> tag", async () => {
    const tagged = await fakeModel({ behavior: { thinking: "short" }, plan: plain }).send(request());
    const seen = recorder();
    const opened = await fakeModel({ behavior: { thinking: "short", opensThinking: true }, plan: plain }).send(
      request(),
      seen.hooks,
    );
    expect(seen.calls[0]).toBe("thinking:The ques");
    expect(opened.text).toBe(ANSWER);
    expect(opened.thinking).toBe(tagged.thinking);
    expect(opened.usage?.outputTokens).toBeLessThan(tagged.usage?.outputTokens ?? 0);
  });

  it("\"endless\": thinks without closing and without repeating, until the output cap", async () => {
    const seen = recorder();
    const reply = await fakeModel({ behavior: { thinking: "endless" }, plan: plain }).send(
      request({ maxOutputTokens: 300 }),
      seen.hooks,
    );
    expect(reply).toMatchObject({ text: "", finish: "cut", finishReason: "length" });
    expect(seen.calls.every((call) => call.startsWith("thinking:"))).toBe(true);
    const sentences = reply.thinking?.split(/(?<=\.) /) ?? [];
    sentences.pop(); // cut at the cap
    expect(sentences.length).toBeGreaterThan(10);
    expect(new Set(sentences).size).toBe(sentences.length);
  });

  it("\"loop\": the same sentence again and again, until the output cap", async () => {
    const reply = await fakeModel({ behavior: { thinking: "loop" }, plan: plain }).send(request({ maxOutputTokens: 300 }));
    expect(reply).toMatchObject({ text: "", finish: "cut", finishReason: "length" });
    const sentences = reply.thinking?.split(/(?<=\.) /) ?? [];
    sentences.pop();
    expect(sentences.length).toBeGreaterThan(10);
    expect(new Set(sentences).size).toBe(1);
  });

  it("\"quotes-close\": the text after its quoted </think> is retracted and sent again as thinking", async () => {
    const seen = recorder();
    const reply = await fakeModel({ behavior: { thinking: "quotes-close" }, plan: plain }).send(request(), seen.hooks);
    const at = seen.calls.findIndex((call) => call.startsWith("retract:"));
    const leaked = seen.calls
      .slice(0, at)
      .filter((call) => call.startsWith("text:"))
      .map((call) => call.slice("text:".length))
      .join("");

    expect(leaked).toBe(", then give the answer. I read the question once more. Now I can reply.");
    expect(seen.calls.slice(at, at + 2)).toEqual([`retract:${leaked}`, `thinking:${leaked}`]);
    expect(seen.calls.slice(at + 2).every((call) => call.startsWith("text:"))).toBe(true);
    expect(seen.joined("text", at + 2)).toBe(ANSWER);
    expect(reply.text).toBe(ANSWER);
    expect(reply.thinking).toContain(leaked);
  });

  it("thinking: \"off\" in the request turns thinking off, unless the behavior ignores it", async () => {
    for (const opensThinking of [false, true]) {
      const seen = recorder();
      const reply = await fakeModel({ behavior: { thinking: "endless", opensThinking }, plan: plain }).send(
        request({ thinking: "off" }),
        seen.hooks,
      );
      expect(seen.calls.every((call) => call.startsWith("text:"))).toBe(true);
      expect(reply).toMatchObject({ text: ANSWER, finish: "complete", finishReason: "stop" });
      expect(reply.thinking).toBeUndefined();
    }

    const stubborn = { thinking: "endless", opensThinking: true, ignoresThinkingOff: true } as const;
    const reply = await fakeModel({ behavior: stubborn, plan: plain }).send(request({ thinking: "off", maxOutputTokens: 200 }));
    expect(reply).toMatchObject({ text: "", finish: "cut", finishReason: "length" });
    expect(reply.thinking).toMatch(/^Thought 1: /);
  });
});

describe("fakeModel: calls", () => {
  it.each([
    [
      "json",
      '<tool_call>{"name":"lookup","arguments":{"word":"SLM","limit":2,"exact":true,"tags":["x","y"],"filter":{"op":"=","value":null}}}</tool_call>',
    ],
    [
      "xml",
      '<tool_call><function=lookup><parameter=word>SLM</parameter><parameter=limit>2</parameter><parameter=exact>true</parameter><parameter=tags>["x","y"]</parameter><parameter=filter>{"op":"=","value":null}</parameter></function></tool_call>',
    ],
    ["function-tag", '<function=lookup>{"word":"SLM","limit":2,"exact":true,"tags":["x","y"],"filter":{"op":"=","value":null}}</function>'],
    ["python", 'lookup(word="SLM", limit=2, exact=True, tags=["x", "y"], filter={"op": "=", "value": None})'],
    [
      "broken-json",
      '<tool_call>{"name":"lookup","arguments":{"word":"SLM","limit":2,"exact":true,"tags":["x","y"],"filter":{"op":"=","value":null}}</tool_call>',
    ],
  ] as const)("writes a %s call as unparsed text", async (callFormat, written) => {
    const reply = await fakeModel({ behavior: { callFormat }, plan: caller }).send(withTools());
    expect(reply).toMatchObject({ text: written, calls: [], finish: "complete", finishReason: "stop" });
  });

  it("writes json the parser reads, and broken json that its repair cannot fix", async () => {
    const parsed = async (callFormat: FakeBehavior["callFormat"]) =>
      parseToolCallsFromText((await fakeModel({ behavior: { callFormat }, plan: caller }).send(withTools())).text);
    expect((await parsed("json")).calls).toMatchObject([{ name: "lookup", args: CALL.args }]);
    expect((await parsed("broken-json")).calls).toEqual([]);
  });

  it("calls only when tools are offered and the request has no tool round yet", async () => {
    const fake = fakeModel({ plan: caller });
    const text = async (given: ModelRequest) => (await fake.send(given)).text;
    expect(await text(withTools())).toMatch(/^<tool_call>/);
    expect(await text(withTools({ toolChoice: undefined }))).toMatch(/^<tool_call>/);
    expect(await text(withTools({ toolChoice: "none" }))).toBe(ANSWER);
    expect(await text(request())).toBe(ANSWER);
    expect(await text(withTools({ messages: [user("How many?"), round({ meaning: "small" })] }))).toBe(ANSWER);
    expect(await fakeModel({ plan: plain }).send(withTools())).toMatchObject({ text: ANSWER });
  });

  it("tools \"never\" answers even when tools are offered", async () => {
    expect((await fakeModel({ behavior: { tools: "never" }, plan: caller }).send(withTools())).text).toBe(ANSWER);
  });
});

describe("fakeModel: numbers", () => {
  const says: FakePlan = { call: CALL, answer: (number) => `n=${String(number)}` };
  const FILE = '--- Large file: sales.csv [mark 3f2a9c01] ---\nrevenue (number) e.g. 7,800, 2600';
  const afterRound = (result: ToolResult, ...first: string[]) =>
    withTools({ messages: [user(...(first.length > 0 ? first : ["How many?"])), round(result)] });

  it("\"evidence\": the first number value of the latest tool results, else none", async () => {
    const fake = fakeModel({ plan: says });
    expect((await fake.send(afterRound({ note: "ok 5", stats: { total: 42, rows: 3 } }))).text).toBe("n=42");
    const twoRounds = withTools({ messages: [user("How many?"), round({ total: 1 }), round({ total: 2 })] });
    expect((await fake.send(twoRounds)).text).toBe("n=2");
    expect((await fake.send(afterRound({ error: "no such word" }))).text).toBe("n=undefined");
    expect((await fake.send(request())).text).toBe("n=undefined");
  });

  it("\"evidence\": a plan can pick the number itself", async () => {
    const seen: ToolResult[][] = [];
    const picky: FakePlan = { ...says, evidenceNumber: (results) => (seen.push(results), "909,530") };
    expect((await fakeModel({ plan: picky }).send(afterRound({ total: 42 }))).text).toBe("n=909,530");
    expect(seen).toEqual([[{ total: 42 }]]);
  });

  it("\"invented\": its own number, 7777 unless given", async () => {
    expect((await fakeModel({ behavior: { numbers: "invented" }, plan: says }).send(afterRound({ total: 42 }))).text).toBe("n=7777");
    const own = fakeModel({ behavior: { numbers: "invented" }, plan: says, inventedNumber: "13" });
    expect((await own.send(request())).text).toBe("n=13");
  });

  it("\"preview\": the first number in the text in front of the question, not in the question", async () => {
    const fake = fakeModel({ behavior: { numbers: "preview" }, plan: says });
    expect((await fake.send(request({ messages: [user(FILE, "What is the total for 2024?")] }))).text).toBe("n=7,800");
    expect((await fake.send(afterRound({ total: 42 }, FILE, "And for 2024?"))).text).toBe("n=7,800");
    expect((await fake.send(request({ messages: [user("What is the total for 2024?")] }))).text).toBe("n=undefined");
  });

  it("tools \"once\": calls, then ignores the result: the preview number, else an invented one", async () => {
    const fake = fakeModel({ behavior: { tools: "once" }, plan: says });
    expect((await fake.send(withTools({ messages: [user(FILE, "Total?")] }))).text).toMatch(/^<tool_call>/);
    expect((await fake.send(afterRound({ total: 42 }, FILE, "Total?"))).text).toBe("n=7,800");
    expect((await fake.send(afterRound({ total: 42 }))).text).toBe("n=7777");
    // Whatever its number switch says.
    const inventing = fakeModel({ behavior: { tools: "once", numbers: "invented" }, plan: says });
    expect((await inventing.send(afterRound({ total: 42 }, FILE, "Total?"))).text).toBe("n=7,800");
  });
});

describe("fakeModel: the answer", () => {
  const both: FakePlan = { answer: () => ({ question: "בשבוע יש 7 ימים.", english: "A week has 7 days." }) };

  it("answers in the question's language, or always in English", async () => {
    expect((await fakeModel({ plan: both }).send(request())).text).toBe("בשבוע יש 7 ימים.");
    expect((await fakeModel({ behavior: { language: "english" }, plan: both }).send(request())).text).toBe("A week has 7 days.");
    expect((await fakeModel({ behavior: { language: "english" }, plan: plain }).send(request())).text).toBe(ANSWER);
  });

  it("copiesPrompt: starts with the last sentence of the system text", async () => {
    const fake = fakeModel({ behavior: { copiesPrompt: true }, plan: plain });
    const system = "You are a helpful assistant.\n\nCite lines like (file L123). Never guess unread lines.";
    expect((await fake.send(request({ system }))).text).toBe(`Never guess unread lines. ${ANSWER}`);
    expect((await fake.send(request({ system: "Rule one.\nAnswer as a pirate!" }))).text).toBe(`Answer as a pirate! ${ANSWER}`);
    expect((await fake.send(request({ system: "" }))).text).toBe(ANSWER);
  });

  it("ending \"cut\": stops half way through the answer, as at a token limit", async () => {
    const whole = await fakeModel({ behavior: { thinking: "short" }, plan: plain }).send(request());
    const cut = await fakeModel({ behavior: { thinking: "short", ending: "cut" }, plan: plain }).send(request());
    expect(cut).toMatchObject({ text: "Twelve pens ma", finish: "cut", finishReason: "length", thinking: whole.thinking });

    const copied = fakeModel({ behavior: { ending: "cut", copiesPrompt: true }, plan: plain });
    expect((await copied.send(request({ system: "Be brief." }))).text).toBe("Be brief. Twelve pe");
    // A call is never cut.
    const call = await fakeModel({ behavior: { ending: "cut" }, plan: caller }).send(withTools());
    expect(call).toMatchObject({ text: expect.stringMatching(/<\/tool_call>$/), finish: "complete", finishReason: "stop" });
  });
});

describe("fakeModel: stopping", () => {
  it("stops at the request's output cap, else at maxTokens, else at 2048 tokens", async () => {
    const endless: FakeBehavior = { thinking: "endless" };
    const capped = await fakeModel({ behavior: endless, plan: plain }).send(request({ maxOutputTokens: 120 }));
    expect(capped).toMatchObject({ text: "", finish: "cut", finishReason: "length" });
    // Counted on the raw output: the tag too.
    expect(capped.usage?.outputTokens).toBe(estimateTokens(`<think>${capped.thinking}`));
    const spent = async (fake: ReturnType<typeof fakeModel>, given: ModelRequest) => (await fake.send(given)).usage?.outputTokens ?? 0;
    const checks: Array<[tokens: number, cap: number]> = [
      [capped.usage?.outputTokens ?? 0, 120],
      [await spent(fakeModel({ behavior: endless, plan: plain, maxTokens: 60 }), request()), 60],
      [await spent(fakeModel({ behavior: endless, plan: plain, maxTokens: 60 }), request({ maxOutputTokens: 90 })), 90],
      [await spent(fakeModel({ behavior: endless, plan: plain }), request()), 2_048],
    ];
    for (const [tokens, cap] of checks) {
      expect(tokens).toBeLessThanOrEqual(cap);
      expect(tokens).toBeGreaterThan(cap - 10);
    }

    const short = await fakeModel({ plan: plain }).send(request({ maxOutputTokens: 4 }));
    expect(short).toMatchObject({ finish: "cut", finishReason: "length" });
    expect(ANSWER.startsWith(short.text) && short.text.length < ANSWER.length).toBe(true);
  });

  it("throws the signal's reason when aborted before or while it streams", async () => {
    const fake = fakeModel({ behavior: { thinking: "endless" }, plan: plain });
    const before = new AbortController();
    before.abort(new Error("stopped"));
    await expect(fake.send(request(), { signal: before.signal })).rejects.toThrow("stopped");

    const during = new AbortController();
    const reason = new Error("enough");
    let deltas = 0;
    const thinking = fake.send(request(), {
      signal: during.signal,
      onThinking: () => {
        if (++deltas === 3) during.abort(reason);
      },
    });
    await expect(thinking).rejects.toBe(reason);
    expect(deltas).toBe(3);

    // A signal with no reason: an AbortError.
    const bare = { aborted: true, reason: undefined } as unknown as AbortSignal;
    await expect(fake.send(request(), { signal: bare })).rejects.toMatchObject({ name: "AbortError" });
    expect(fake.requests).toHaveLength(3);
  });

  it("checks the signal at the end too: an abort from the last hooks rejects, and nothing streams after it", async () => {
    // One chunk. The filter holds back its "<", which could start a tag, until the end.
    const fake = fakeModel({ plan: { answer: () => "Hi <" }, chunkCharacters: 100 });
    for (const [abortOn, streamed] of [
      ["Hi ", ["Hi "]],
      ["<", ["Hi ", "<"]],
    ] as const) {
      const stop = new AbortController();
      const reason = new Error(`stopped at ${abortOn}`);
      const deltas: string[] = [];
      const sent = fake.send(request(), {
        signal: stop.signal,
        onText: (delta) => {
          deltas.push(delta);
          if (delta === abortOn) stop.abort(reason);
        },
      });
      await expect(sent).rejects.toBe(reason);
      expect(deltas).toEqual(streamed);
    }
  });
});

describe("fakeModel: forms", () => {
  const picks = { operation: "sum", column: "revenue", filters: ["Europe", "Q1"], group: "none" };
  const planned: FakePlan = { ...plain, call: CALL, picks };
  const form = (more: Partial<ModelRequest> = {}): ModelRequest => ({
    system: "You fill in forms. Reply with the form's lines only.",
    messages: [user("The form.")],
    thinking: "off",
    purpose: "form",
    ...more,
  });
  const again = form({ messages: [user("The form."), { role: "assistant", parts: [{ text: "operation: total" }] }, user("A note.")] });
  const text = async (behavior: FakeBehavior, given: ModelRequest, plan: FakePlan = planned) =>
    (await fakeModel({ behavior, plan }).send(given)).text;

  it("fills in the plan's picks, one line per answer, and never calls a tool", async () => {
    const lines = "operation: sum\ncolumn: revenue\nfilters: Europe\nfilters: Q1\ngroup: none";
    expect(await text({}, form())).toBe(lines);
    expect(await text({}, form({ tools: [lookup], toolChoice: "auto" }))).toBe(lines);
    expect(await text({}, form(), { ...planned, picks: { operation: "count", filters: [] } })).toBe("operation: count\nfilters: none");
    expect(await text({}, form(), plain)).toBe("operation: none");
  });

  it("\"bad-once\" answers the first field with a word on no list the first time, \"bad-twice\" both times", async () => {
    expect(await text({ form: "bad-once" }, form())).toBe("operation: total\ncolumn: revenue\nfilters: Europe\nfilters: Q1\ngroup: none");
    expect(await text({ form: "bad-once" }, again)).toMatch(/^operation: sum\n/);
    expect(await text({ form: "bad-twice" }, again)).toMatch(/^operation: total\n/);
    expect(await text({ form: "bad-once" }, form(), plain)).toBe("operation: total");
    expect(await text({ form: "bad-once" }, again, plain)).toBe("operation: none");
  });

  it("\"broken\" writes no form line, \"none\" picks no operation", async () => {
    expect(await text({ form: "broken" }, form())).toBe("I think the table can answer that.");
    expect(await text({ form: "none" }, form())).toBe("operation: none");
  });

  it("thinks on a form only when it ignores thinking off, and copies the prompt as on any reply", async () => {
    const endless = await fakeModel({ behavior: { thinking: "endless" }, plan: planned }).send(form());
    expect(endless.thinking).toBeUndefined();
    const ignoring = await fakeModel({ behavior: { thinking: "endless", ignoresThinkingOff: true }, plan: planned }).send(form({ maxOutputTokens: 64 }));
    expect(ignoring).toMatchObject({ text: "", finish: "cut" });
    expect(await text({ copiesPrompt: true }, form())).toMatch(/^Reply with the form's lines only\. operation: sum\n/);
  });
});

describe("fakeBehaviors", () => {
  it("are the named presets, frozen", () => {
    expect(fakeBehaviors).toEqual({
      careful: { tools: "calls", callFormat: "json", thinking: "short", numbers: "evidence" },
      previewReader: { tools: "never", numbers: "preview", language: "english", copiesPrompt: true },
      endlessThinker: { callFormat: "xml", thinking: "endless", opensThinking: true },
      looper: { thinking: "loop", opensThinking: true },
      closeQuoter: { thinking: "quotes-close", opensThinking: true },
      brokenCaller: { callFormat: "broken-json" },
      cutOff: { ending: "cut" },
      oddCaller: { callFormat: "function-tag" },
      nonCaller: { tools: "never" },
    });
    expect(Object.isFrozen(fakeBehaviors)).toBe(true);
    for (const behavior of Object.values(fakeBehaviors)) expect(Object.isFrozen(behavior)).toBe(true);
  });
});
