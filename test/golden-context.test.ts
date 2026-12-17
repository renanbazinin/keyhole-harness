// Golden record of askWithHarness: what is sent as the conversation grows. Stand-ins for old
// tool rounds, the guard before a send, recovery after a context overflow, and earlier messages.
import { expect, test } from "vitest";
import type { ChatMessage, ToolResult } from "../src/index.js";
import { call, overflow, read, storeWith, tool, user } from "./helpers/fixtures.js";
import { fakeDate, group, note } from "./helpers/record.js";

fakeDate();

const withLog = async (question = "Read the log") => ({
  store: await storeWith("log"),
  documentIds: ["log"],
  messages: user(question),
});
const raw = (turn: number) => ({ provider: `turn${turn}` });
const reading = (from: number, to: number, id: string, turn: number) => ({ text: "", calls: [read(from, to, id)], raw: raw(turn) });

test("11 stand-ins for old tool rounds", async () => {
  const g = group("11-masking");
  const wide = { model: { capabilities: { contextTokens: 32_768, supportsTools: true } } };
  const bigTool = tool("big_tool", () => ({
    document: "virtual.txt",
    rows: Array.from({ length: 30 }, (_, at) => `row ${at} of the virtual table`),
    info: "thirty rows",
  }));
  await g.ask(
    "one round of every kind of result, then four more rounds",
    [
      {
        text: "",
        raw: raw(1),
        calls: [
          read(1, 40, "m1"),
          call("search_document", { document_id: "log", query: "WARN", mode: "exact", max_results: 10, context_lines: 1 }, "m2"),
          call("search_document", { document_id: "log", query: "took (\\d+)ms", mode: "regex", group_by: "capture" }, "m3"),
          call("aggregate_table", { document_id: "csv", metrics: ["count", "sum:amount"], group_by: ["region", "product"] }, "m4"),
          call("get_document_overview", { document_id: "log" }, "m5"),
          call("big_tool", {}, "m6"),
          read(1, 2, "m7"),
          read(1, 2, "m8", "nope"),
        ],
      },
      { text: "", raw: raw(2), calls: [call("search_document", { document_id: "log", query: "slow query shard", max_results: 5 }, "m9")] },
      reading(43, 44, "m10", 3),
      reading(45, 46, "m11", 4),
      reading(47, 48, "m12", 5),
      { text: "Done (app.log L43)." },
    ],
    {
      store: await storeWith("log", "csv"),
      documentIds: ["log", "csv"],
      messages: user("Look at everything"),
      extraTools: [bigTool],
      budget: { contextTokens: 32_768 },
      skills: false,
    },
    wide,
  );
  const three = [reading(1, 40, "k1", 1), reading(43, 44, "k2", 2), reading(45, 46, "k3", 3), { text: "Done." }];
  await g.ask("keepFullRounds -3.7 counts as 0: a round is replaced before the model saw it", three, { ...(await withLog()), keepFullRounds: -3.7 });
  await g.ask("keepFullRounds 1.9 counts as 1", three, { ...(await withLog()), keepFullRounds: 1.9 });
  await g.ask("keepFullRounds that is no number: nothing is replaced", three, { ...(await withLog()), keepFullRounds: Number.NaN });
  await g.end();
});

test("12 the guard before a send", async () => {
  const g = group("12-proactive-guard");
  await g.ask(
    "a window of 2,048: the guard lowers keepFullRounds without an event of its own",
    [reading(1, 45, "g1", 1), reading(46, 90, "g2", 2), reading(91, 135, "g3", 3), { text: "Done." }],
    { ...(await withLog()), budget: { contextTokens: 2_048, toolResultCharacters: 3_200 } },
  );
  await g.ask(
    "a window of 600: above it from the first turn; the large result is halved, then replaced, before every send",
    [{ text: "", calls: [read(1, 45, "s1"), read(1, 2, "s2")] }, { text: "", calls: [read(46, 47, "s3")] }, { text: "Done." }],
    { ...(await withLog()), budget: { contextTokens: 600 } },
  );
  await g.end();
});

test("13 recovery after a context overflow", async () => {
  const g = group("13-overflow");
  const one = reading(1, 40, "o1", 1);
  await g.ask(
    "two rounds, an overflow, an answer: keepFullRounds 2 to 1",
    [one, reading(41, 80, "o2", 2), { throw: overflow() }, { text: "Done." }],
    await withLog(),
  );
  await g.ask(
    "keepFullRounds 1, one round, two overflows: 1 to 0, then the results are halved; the next turn starts from the whole results",
    [one, { throw: overflow() }, { throw: overflow() }, reading(43, 44, "o2", 2), { text: "Done." }],
    { ...(await withLog()), keepFullRounds: 1 },
  );
  await g.ask(
    "one round, three overflows: the first retry is the same request; what was gathered is returned",
    [one, { throw: overflow() }, { throw: overflow() }, { throw: overflow() }],
    await withLog(),
  );
  await g.ask("three overflows on the first turn: rejects", [{ throw: overflow() }, { throw: overflow() }, { throw: overflow() }], await withLog());
  await g.ask(
    "keepFullRounds 0 and a small result: nothing to halve, one failed send",
    [reading(1, 2, "o1", 1), { throw: overflow() }],
    { ...(await withLog()), keepFullRounds: 0 },
  );
  await g.ask(
    "keepFullRounds 1, three rounds with raw, two overflows: the round after a halved one loses raw",
    [reading(1, 2, "o1", 1), reading(100, 140, "o2", 2), reading(150, 151, "o3", 3), { throw: overflow() }, { throw: overflow() }, { text: "Done." }],
    { ...(await withLog()), keepFullRounds: 1 },
  );
  await g.ask(
    "keepFullRounds 5: 5 to 1 to 0",
    [one, { throw: overflow() }, { throw: overflow() }, { text: "Done." }],
    { ...(await withLog()), keepFullRounds: 5 },
  );
  await g.ask(
    "a plain Error worded like an overflow",
    [one, { throw: new Error("prompt is too long: 9500 tokens") }, { text: "Done." }],
    await withLog(),
  );
  await g.ask(
    "an overflow on the retry after a nudge: the nudge is sent again",
    [{ text: "" }, { throw: overflow() }, { text: "Answer." }],
    { store: await storeWith(), documentIds: [], messages: user("Hello") },
  );
  await g.ask("bypassHarness: an overflow is not recovered", [{ throw: overflow() }], { ...(await withLog()), bypassHarness: true });
  await g.end();
});

test("17 earlier messages", async () => {
  const g = group("17-history");
  const content = Array.from({ length: 40 }, (_, at) => `${at + 1}| line ${at + 1} of an earlier read`).join("\n");
  const earlierRead: ToolResult = { document: "app.log", lines: "1-40", total_lines: 160, content };
  const messages: ChatMessage[] = [
    { role: "user", text: "First question" },
    { role: "model", text: "First answer" },
    {
      role: "tools",
      calls: [
        { id: "h1", name: "read_document", args: { document_id: "log", start_line: 1, end_line: 40 }, result: earlierRead, deduped: true, masked: false },
        {
          name: "search_document",
          args: { document_id: "log" },
          result: { document: "app.log", passages: [{ lines: "5-9", text: "p".repeat(500) }, { lines: "x" }, { lines: 12 }, { lines: "9-3" }] },
        },
      ],
    },
    { role: "assistant", parts: [{ text: "Second answer, part one" }, { text: "part two", extra: true } as { text: string }] },
    { role: "user", parts: [{ text: "Second question" }, { text: "with a second part" }] },
  ];
  await g.ask(
    "text turns, a tool round and messages in parts",
    [
      (request) => {
        const round = request.messages[2];
        note(`the earlier result is passed on as the same object: ${round?.role === "tools" && round.answers[0]?.result === earlierRead}`);
        return { text: "", calls: [read(50, 60, "h2")] };
      },
      { text: "", calls: [read(61, 62, "h3")] },
      { text: "Five (app.log L55)." },
    ],
    { store: await storeWith("log"), documentIds: ["log"], messages },
  );
  expect(earlierRead).toEqual({ document: "app.log", lines: "1-40", total_lines: 160, content });

  const again = { document_id: "log", start_line: 1, end_line: 40 };
  const standIn = { document: "app.log", dropped: true, lines: "81-90", total_lines: 160, note: "Masked stand-in: lines were shown earlier." };
  await g.ask(
    "three earlier tool rounds: the oldest is replaced on turn 1; earlier rounds are never looked at for repeats",
    [{ text: "", calls: [call("read_document", again, "r1")] }, { text: "", calls: [call("read_document", again, "r2")] }, { text: "Done." }],
    {
      store: await storeWith("log"),
      documentIds: ["log"],
      messages: [
        { role: "user", text: "First question" },
        { role: "tools", calls: [{ id: "a1", name: "read_document", args: again, result: earlierRead }] },
        { role: "assistant", text: "First answer" },
        { role: "user", text: "Second question" },
        { role: "tools", calls: [{ id: "b1", name: "read_document", args: { document_id: "log", start_line: 81, end_line: 90 }, result: standIn }] },
        { role: "tools", calls: [{ id: "c1", name: "toy", args: {}, result: { output: "small" } }] },
        { role: "assistant", text: "Second answer" },
        { role: "user", text: "Third question" },
      ],
    },
  );
  await g.ask("the last message is not from the user", [], {
    store: await storeWith("log"),
    documentIds: ["log"],
    messages: [...user("Question"), { role: "assistant", text: "Answer" }],
  });
  await g.ask("no messages", [], { store: await storeWith("log"), documentIds: ["log"], messages: [] });
  await g.end();
});
