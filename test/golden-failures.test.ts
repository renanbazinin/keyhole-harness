// Golden record of askWithHarness: what fails. Errors of the model and of tools, a signal that is
// aborted, options that are refused, the other way into the loop, and listeners that throw.
import { expect, test } from "vitest";
import {
  askWithHarness,
  createBrowserFiles,
  ModelRequestError,
  type AskOptions,
  type DocumentStore,
  type HarnessEvent,
} from "../src/index.js";
import { auth, call, read, server, storeWith, tool, user } from "./helpers/fixtures.js";
import { fakeDate, group, note } from "./helpers/record.js";

fakeDate();

const withLog = async (question = "Read the log") => ({
  store: await storeWith("log"),
  documentIds: ["log"],
  messages: user(question),
});
const one = { text: "", calls: [read(1, 3, "e1")] };
const stopped = () => new Error("stopped by the test");

// Wording that belongs to the JavaScript engine is taken from the engine at run time and kept out
// of the golden files.
const messageOf = (run: () => unknown): string => {
  try {
    run();
  } catch (error) {
    return (error as Error).message;
  }
  return "";
};
const readOfNull = messageOf(() => (null as unknown as { error: unknown }).error);
const defaultAbort = messageOf(() => AbortSignal.abort().throwIfAborted());

test("14 errors", async () => {
  const g = group("14-errors");
  expect(readOfNull).not.toBe("");
  await g.ask(
    "a streamed attempt fails with 503 while a < is held back; the retry streams from the start",
    [{ streamThinking: ["thinking a"], streamText: ["Hel", "<to"], throw: server() }, { streamText: ["Hello ", "world."] }],
    await withLog(),
  );
  await g.ask("401 on the first turn: rejects", [{ throw: auth() }], await withLog());
  await g.ask(
    "401 after a round: what was gathered is returned, with the thinking of both turns",
    [{ ...one, streamThinking: ["plan"] }, { streamThinking: ["more"], streamText: ["par"], throw: auth() }],
    await withLog(),
  );
  await g.ask("503 three times after a round: returned", [one, { throw: server() }, { throw: server() }, { throw: server() }], await withLog());
  await g.ask("a plain Error after a round: rejects", [one, { throw: new Error("boom") }], await withLog());
  await g.ask(
    "an extra tool that throws and a tool nobody declared: error answers, the ask goes on",
    [{ text: "", calls: [call("exploder", {}, "x1"), call("nope_tool", {}, "x2")] }, { text: "Both failed." }],
    {
      ...(await withLog()),
      extraTools: [
        tool("exploder", () => {
          throw new Error("tool exploded");
        }),
      ],
    },
  );
  await g.ask(
    "an extra tool whose describe throws: rejects before the call starts",
    [{ text: "", calls: [call("unclear", {}, "d1")] }],
    {
      ...(await withLog()),
      extraTools: [
        tool(
          "unclear",
          () => ({ output: "never" }),
          () => {
            throw new Error("describe exploded");
          },
        ),
      ],
    },
  );
  await g.ask(
    "429 that names a wait, then the answer",
    [{ throw: new ModelRequestError("rate limit reached", 429, { retryAfterMs: 1 }) }, { text: "Fine." }],
    await withLog(),
  );
  const timeout = () => Object.assign(new Error("timed out"), { kind: "timeout", retryAfterMs: 1 });
  await g.ask("a plain Error with kind timeout, three times: rejects", [{ throw: timeout() }, { throw: timeout() }, { throw: timeout() }], await withLog());
  await g.ask("a thrown object that is no Error, with a kind, after a round: returned", [one, { throw: { kind: "invalid", detail: "x" } }], await withLog());
  await g.ask("an Error with status 418 only: its kind is worked out", [{ throw: Object.assign(new Error("teapot"), { status: 418 }) }], await withLog());
  await g.ask(
    "status 0 is retried",
    [{ throw: Object.assign(new Error("fetch failed"), { status: 0, retryAfterMs: 1 }) }, { text: "Fine." }],
    await withLog(),
  );
  await g.ask(
    "402 after a round: not retried, returned",
    [one, { throw: new ModelRequestError("Payment required", 402) }],
    await withLog(),
  );
  await g.ask(
    "an extra tool that returns null: the loop fails after the call started",
    [{ text: "", calls: [call("nothing", {}, "z1")] }],
    { ...(await withLog()), extraTools: [tool("nothing", () => null)] },
    { scrub: [readOfNull] },
  );
  {
    const inner = await storeWith("log");
    const offline: DocumentStore = {
      put: (document) => inner.put(document),
      get: () => Promise.reject(new Error("store offline")),
      getMeta: (id) => inner.getMeta(id),
      readLines: (id, from, to) => inner.readLines(id, from, to),
      list: () => inner.list(),
      delete: (id) => inner.delete(id),
    };
    await g.ask("a store that fails to load: rejects before any event", [], { store: offline, documentIds: ["log"], messages: user("Read") });
  }
  await g.end();
});

test("15 an aborted signal", async () => {
  const g = group("15-abort");
  expect(defaultAbort).not.toBe("");
  {
    const controller = new AbortController();
    controller.abort(stopped());
    await g.ask("aborted before the call, with a reason", [{ text: "never" }], { ...(await withLog()), signal: controller.signal });
  }
  await g.ask("aborted before the call, with no reason given", [{ text: "never" }], { ...(await withLog()), signal: AbortSignal.abort() }, { scrub: [defaultAbort] });
  {
    const controller = new AbortController();
    const aborter = tool("aborter", (_args, context) => {
      note(`context.signal is the signal given: ${context.signal === controller.signal}`);
      controller.abort(stopped());
      return { output: "aborted" };
    });
    await g.ask(
      "a tool aborts and returns: the rest of the round runs, the next turn does not start",
      [{ text: "", calls: [call("aborter", {}, "a1"), read(1, 2, "a2")] }, { text: "never" }],
      { ...(await withLog()), signal: controller.signal, extraTools: [aborter] },
    );
  }
  {
    const controller = new AbortController();
    const aborter = tool("aborter", () => {
      controller.abort(stopped());
      throw controller.signal.reason;
    });
    await g.ask(
      "a tool aborts and throws the reason: an error answer, and a search after it fails the same way",
      [
        { text: "", calls: [call("aborter", {}, "a1"), call("search_document", { document_id: "log", query: "ERROR", mode: "exact" }, "a2")] },
        { text: "never" },
      ],
      { ...(await withLog()), signal: controller.signal, extraTools: [aborter] },
    );
  }
  {
    const controller = new AbortController();
    await g.ask(
      "aborted while the model answers",
      [
        (_request, hooks) => {
          note(`hooks.signal is the signal given: ${hooks?.signal === controller.signal}`);
          controller.abort(stopped());
          return { streamText: ["par"], throw: controller.signal.reason };
        },
      ],
      { ...(await withLog()), signal: controller.signal },
    );
  }
  {
    const controller = new AbortController();
    await g.ask(
      "aborted while waiting to retry a 503 that names no wait",
      [
        () => {
          setTimeout(() => controller.abort(stopped()), 0);
          return { throw: new ModelRequestError("Upstream overloaded", 503) };
        },
        { text: "never" },
      ],
      { ...(await withLog()), signal: controller.signal },
    );
  }
  await g.end();
});

test("25 refused options and the other way in", async () => {
  const g = group("25-options-and-entry");
  const chat = async () => ({ store: await storeWith(), documentIds: [], messages: user("Hello") });
  await g.ask("two bad budget fields: the first in the order of the checks is named", [{ text: "never" }], {
    ...(await withLog()),
    budget: { contextTokens: 0, inlineTokens: -5 },
  });
  await g.ask("mapChunkTokens above the window, with no file", [{ text: "never" }], { ...(await chat()), budget: { mapChunkTokens: 9_000 } });
  await g.ask("reservedTokens above the window", [{ text: "never" }], { ...(await chat()), budget: { reservedTokens: 9_000 } });
  await g.ask(
    "through createBrowserFiles(store).ask",
    [one, { text: "Read (app.log L1)." }],
    await withLog(),
    { via: ({ store, ...options }) => createBrowserFiles(store).ask(options) },
  );
  await g.end();
});

type Listener = "onEvent" | "onText" | "onThinking";

/** The ask with one listener that, after the recorder's own, throws when `when` says so. */
const throwing =
  (name: Listener, when: (given: unknown) => boolean = () => true, error: unknown = new Error(`${name} exploded`)) =>
  (options: AskOptions) => {
    const recorded = options[name] as ((given: unknown) => void) | undefined;
    const listener = (given: unknown) => {
      recorded?.(given);
      if (when(given)) throw error;
    };
    return askWithHarness({ ...options, [name]: listener });
  };

/** True at the nth event of a type. */
const eventOf = (type: HarnessEvent["type"], nth = 1) => {
  let seen = 0;
  return (given: unknown) => (given as HarnessEvent).type === type && ++seen === nth;
};

test("26 listeners that throw", async () => {
  const g = group("26-throwing-listeners");
  const chat = async () => ({ store: await storeWith(), documentIds: [], messages: user("Hello") });
  await g.ask("onEvent throws at the plan event: rejects, with no error event", [{ text: "never" }], await withLog(), {
    via: throwing("onEvent", eventOf("plan")),
  });
  await g.ask(
    "onEvent throws at the second turn_start, after a round: an error event, and it rejects as the error has no kind",
    [one, { text: "never" }],
    await withLog(),
    { via: throwing("onEvent", eventOf("turn_start", 2)) },
  );
  await g.ask(
    "the same with an error that has a kind: what was gathered is returned",
    [one, { text: "never" }],
    await withLog(),
    { via: throwing("onEvent", eventOf("turn_start", 2), server()) },
  );
  await g.ask(
    "onText throws at the first streamed piece: the request fails with it and is not sent again; no text_delta",
    [{ streamText: ["Hel", "lo."] }],
    await chat(),
    { via: throwing("onText") },
  );
  await g.ask(
    "onThinking throws: the thinking is kept, without a thinking_delta",
    [{ streamThinking: ["Hm."], text: "Hi." }],
    await chat(),
    { via: throwing("onThinking") },
  );
  await g.ask("onEvent throws at the error event: its error is thrown in place of the model's", [{ throw: auth() }], await chat(), {
    via: throwing("onEvent", eventOf("error")),
  });
  await g.ask("onEvent throws at complete: rejects after the whole answer, with no error event", [{ text: "Hi." }], await chat(), {
    via: throwing("onEvent", eventOf("complete")),
  });
  await g.ask(
    "bypassHarness, onEvent throws at complete: an error event after complete, and it rejects",
    [{ text: "Hi." }],
    { ...(await chat()), bypassHarness: true },
    { via: throwing("onEvent", eventOf("complete")) },
  );
  await g.end();
});
