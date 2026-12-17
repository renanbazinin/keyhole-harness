// Golden record of askWithHarness: edges the other golden files leave open. What is done by the
// time the call returns, and small rules of the loop, the tools and the files that only show with
// particular input.
import { test } from "vitest";
import { askWithHarness, type AskOptions, type HarnessEvent } from "../src/index.js";
import { call, overflow, read, server, storeWith, tool, user } from "./helpers/fixtures.js";
import { fakeDate, group, note } from "./helpers/record.js";

fakeDate();

const chat = async (question = "Hello") => ({ store: await storeWith(), documentIds: [], messages: user(question) });
const withLog = async () => ({ store: await storeWith("log"), documentIds: ["log"], messages: user("Read the log") });
const stopped = () => new Error("stopped by the test");

/** askWithHarness, with a line in the record when the call returns; then `after`, in the same tick. */
const sameTick = (after?: () => void) => (options: AskOptions) => {
  const promise = askWithHarness(options);
  note("the call returned");
  after?.();
  return promise;
};

/** The ask with the recorder's onEvent, then `also` for each event. */
const alsoOnEvent = (also: (event: HarnessEvent) => void) => (options: AskOptions) =>
  askWithHarness({
    ...options,
    onEvent: (event) => {
      options.onEvent?.(event);
      also(event);
    },
  });

test("27 what is done when the call returns", async () => {
  const g = group("27-call-tick");
  await g.ask("no file: the first request is sent before the call returns", [{ text: "Hi." }], await chat(), { via: sameTick() });
  {
    const controller = new AbortController();
    await g.ask(
      "no file, aborted in the same tick as the call; the model honours the signal",
      [
        async (_request, hooks) => {
          await new Promise((done) => setTimeout(done, 0));
          return hooks?.signal?.aborted ? { throw: hooks.signal.reason } : { text: "Hi." };
        },
      ],
      { ...(await chat()), signal: controller.signal },
      { via: sameTick(() => controller.abort(stopped())) },
    );
  }
  {
    const controller = new AbortController();
    await g.ask(
      "no file, aborted in the same tick as the call; the model ignores the signal: the answer is returned",
      [{ text: "Hi." }],
      { ...(await chat()), signal: controller.signal },
      { via: sameTick(() => controller.abort(stopped())) },
    );
  }
  {
    const controller = new AbortController();
    controller.abort(stopped());
    await g.ask(
      "aborted before the call: the call returns a promise, which rejects",
      [{ text: "never" }],
      { ...(await chat()), signal: controller.signal },
      { via: sameTick() },
    );
  }
  await g.ask("onEvent is read from the options at each event and called as their method", [{ text: "Hi." }], await chat(), {
    via: (options) => {
      const recorded = options.onEvent;
      const given: AskOptions = {
        ...options,
        onEvent(event) {
          note(`first listener, this is the options: ${this === given}`);
          recorded?.(event);
          if (event.type === "turn_start") {
            given.onEvent = (later) => {
              note("second listener");
              recorded?.(later);
            };
          }
        },
      };
      return askWithHarness(given);
    },
  });
  // onText and onThinking as methods that replace themselves after their first call.
  const textListeners = (options: AskOptions) => {
    const text = options.onText;
    const thinking = options.onThinking;
    const given: AskOptions = {
      ...options,
      onText(delta) {
        note(`first onText, this is the options: ${this === given}`);
        text?.(delta);
        given.onText = (later) => {
          note("second onText");
          text?.(later);
        };
      },
      onThinking(delta) {
        note(`first onThinking, this is the options: ${this === given}`);
        thinking?.(delta);
        given.onThinking = (later) => {
          note("second onThinking");
          thinking?.(later);
        };
      },
    };
    return askWithHarness(given);
  };
  await g.ask(
    "onText and onThinking are read from the options at each call and called as their methods",
    [{ streamThinking: ["Thin", "king."], streamText: ["Hel", "lo."] }],
    await chat(),
    { via: textListeners },
  );
  await g.ask(
    "the same with bypassHarness",
    [{ streamThinking: ["Thin", "king."], streamText: ["Hel", "lo."] }],
    { ...(await chat()), bypassHarness: true },
    { via: textListeners },
  );
  await g.ask(
    "a refused budget: the call returns a promise, which rejects",
    [{ text: "never" }],
    { ...(await chat()), budget: { inlineTokens: -5 } },
    { via: sameTick() },
  );
  await g.end();
});

test("28 small rules of the loop", async () => {
  const g = group("28-loop-edges");
  const echo = tool("echo", () => ({ output: "echoed" }));
  const withEcho = async () => ({ ...(await chat()), extraTools: [echo], maxTurns: 2 });
  await g.ask(
    "a streamed tool turn, then a final answer that is not streamed: the answer still gets its text_delta",
    [{ streamText: ["Checking. "], calls: [call("echo", {}, "c1")] }, { text: "Answer." }],
    await withEcho(),
  );
  await g.ask(
    "thinking in the reply of two sends, not streamed: both are passed on",
    [{ thinking: "first", calls: [call("echo", {}, "c1")] }, { thinking: "second", text: "Answer." }],
    await withEcho(),
  );
  await g.ask(
    "tokenScale 1.37: each part of the request is rounded up on its own",
    [{ text: "ok" }],
    await chat("Hi there, how are things going today?"),
    { model: { capabilities: { contextTokens: 8_192, tokenScale: 1.37 } } },
  );
  await g.ask("a final text of only whitespace, twice: not answered", [{ text: "   " }, { text: " \n " }], await chat());
  await g.ask("reservedTokens 0.5: taken as 0, the ask runs", [{ text: "ok" }], { ...(await chat()), budget: { reservedTokens: 0.5 } });
  await g.ask("bypassHarness 1, as an untyped caller may give it: the harness runs", [{ text: "ok" }], {
    store: await storeWith("notes"),
    documentIds: ["notes"],
    messages: user("Summarize"),
    bypassHarness: 1 as unknown as boolean,
  });
  await g.ask("limits.callsPerTurn 0 counts as 1", [{ text: "", calls: [read(1, 5, "a")] }, { text: "Done." }], {
    ...(await withLog()),
    limits: { callsPerTurn: 0 },
  });
  await g.ask(
    "a model window of 0 is no limit: the budget stays 8,192 and no round is replaced",
    [{ text: "", calls: [read(1, 30, "a")] }, { text: "", calls: [read(31, 40, "b")] }, { text: "Done." }],
    await withLog(),
    { model: { capabilities: { contextTokens: 0, supportsTools: true } } },
  );
  await g.end();
});

test("29 small rules of the tools and the files", async () => {
  const g = group("29-tool-and-file-edges");
  const regex = (query: string, id: string) => call("search_document", { document_id: "log", query, mode: "regex" }, id);
  await g.ask(
    "a malformed call between two failed regex searches: the second still gets the hint",
    [{ text: "", calls: [regex("(a+)+", "a"), { id: "b", name: "read_document", args: {}, problem: "bad json" }, regex("(a+)+", "c")] }, { text: "Done." }],
    await withLog(),
  );
  await g.ask(
    "two earlier reads cover a third: it points at the first",
    [{ text: "", calls: [read(1, 20, "a")] }, { text: "", calls: [read(1, 30, "b")] }, { text: "", calls: [read(5, 10, "c")] }, { text: "Done." }],
    await withLog(),
  );
  await g.ask(
    "a microtask queued at tool_call_start of a repeated call runs after the round",
    [{ text: "", calls: [read(1, 30, "a"), read(10, 20, "b")] }, { text: "Done." }],
    await withLog(),
    {
      via: alsoOnEvent((event) => {
        if (event.type === "tool_call_start") queueMicrotask(() => note(`microtask queued at the start of ${event.callId}`));
      }),
    },
  );
  {
    let thrown = false;
    await g.ask(
      "onEvent throws at the first tool_call_end: the partial holds that step",
      [{ text: "", calls: [read(1, 20, "a")] }, { text: "never" }],
      await withLog(),
      {
        via: alsoOnEvent((event) => {
          if (event.type === "tool_call_end" && !thrown) {
            thrown = true;
            throw server();
          }
        }),
      },
    );
  }
  await g.ask(
    "keepFullRounds 0, a read of 701 to 1,000 characters, an overflow: the result is halved",
    [{ text: "", calls: [read(1, 10, "a")] }, { throw: overflow() }, { text: "Done." }],
    { ...(await withLog()), keepFullRounds: 0 },
  );
  await g.ask(
    "keepFullRounds 0, a long search, an overflow: the search keeps its shape when halved",
    [
      { text: "", calls: [call("search_document", { document_id: "log", query: "ERROR", mode: "exact", context_lines: 1 }, "a")] },
      { throw: overflow() },
      { text: "Done." },
    ],
    { ...(await withLog()), keepFullRounds: 0 },
  );
  await g.ask(
    "limits.wholeDocumentReads 1 counts per file: two files are read whole once each",
    [
      {
        text: "",
        calls: [
          call("analyze_whole_document", { document_id: "short", task: "Summarize the errors" }, "a"),
          call("analyze_whole_document", { document_id: "notes", task: "Summarize the errors" }, "b"),
        ],
      },
      { text: "Done." },
    ],
    {
      store: await storeWith("short", "notes"),
      documentIds: ["short", "notes"],
      messages: user("Summarize"),
      budget: { inlineTokens: 1_000, mapChunkTokens: 700 },
      limits: { wholeDocumentReads: 1 },
    },
    { model: { generateText: () => "A summary." } },
  );
  await g.ask("an id missing from the store, listed first: the files after it are loaded", [{ text: "ok" }], {
    store: await storeWith("notes"),
    documentIds: ["missing", "notes"],
    messages: user("Summarize"),
  });
  await g.ask(
    "a tool call on a requested id that is missing from the store: unknown, with no store call",
    [{ text: "", calls: [read(1, 2, "a", "missing")] }, { text: "Done." }],
    { ...(await withLog()), documentIds: ["log", "missing"] },
  );
  await g.ask(
    "a whole file and a card with tokenScale 1.37: each text is rounded up on its own",
    [{ text: "ok" }],
    { store: await storeWith("log", "notes"), documentIds: ["log", "notes"], messages: user("Summarize") },
    { model: { capabilities: { contextTokens: 8_192, tokenScale: 1.37 } } },
  );
  await g.ask("no file, a citation: listed as unchecked", [{ text: "It is there (L12)." }], await chat("Where?"));
  await g.ask(
    "two files, a citation that names none: unchecked",
    [{ text: "The launch moved (L2)." }],
    { store: await storeWith("notes", "sales"), documentIds: ["notes", "sales"], messages: user("Where?"), skills: false },
  );
  await g.end();
});
