// Golden record of askWithHarness: how a turn ends. Malformed and empty replies and their one
// nudge, the turn limit, the filter on streamed text, and replies that never reach onText.
import { test } from "vitest";
import type { ToolCall } from "../src/index.js";
import { read, server, storeWith, tag, user } from "./helpers/fixtures.js";
import { fakeDate, group } from "./helpers/record.js";

fakeDate();

const withLog = async (question = "Read the log") => ({
  store: await storeWith("log"),
  documentIds: ["log"],
  messages: user(question),
});
const broken = (id: string): ToolCall => ({ id, name: "read_document", args: {}, problem: "bad json" });
const lines = (from: number, to: number) => ({ document_id: "log", start_line: from, end_line: to });
// What an adapter passes on when it could not read the arguments of a call.
const withRaw = (call: ToolCall, rawArgs: string): ToolCall => Object.assign(call, { rawArgs });

test("09 malformed and empty replies", async () => {
  const g = group("09-malformed-empty");
  await g.ask(
    "a call with a problem beside a good one: no nudge",
    [{ text: "", calls: [broken("p1"), read(1, 3, "p2")] }, { text: "Line one (app.log L1)." }],
    await withLog(),
  );
  await g.ask(
    "finish malformed_call beside a good call: no nudge",
    [{ text: "", calls: [read(1, 2, "v1")], finish: "malformed_call" }, { text: "Done." }],
    await withLog(),
  );
  await g.ask(
    "finish malformed_call without a call, then a call with a problem, then the answer",
    [{ text: "", calls: [], finish: "malformed_call" }, { text: "", calls: [broken("m1")] }, { text: "Done." }],
    await withLog(),
  );
  await g.ask("empty twice", [{ text: "" }, { text: "" }], await withLog());
  await g.ask(
    "empty, then a call, then the answer: the nudge is not kept",
    [{ text: "", finish: "empty" }, { text: "", calls: [read(1, 3, "n1")] }, { text: "Three lines (app.log L2)." }],
    await withLog(),
  );
  await g.ask(
    "a call written as text with broken JSON is repaired",
    [
      { text: "Checking.\n<tool_call>{name: 'read_document', arguments: {document_id: 'log', start_line: 1, end_line: 3,}}</tool_call>" },
      { text: "Read (app.log L1)." },
    ],
    await withLog(),
  );
  await g.ask(
    "native calls with a problem and their raw arguments: one is repaired, two are not",
    [
      {
        text: "",
        calls: [
          withRaw({ name: "read_document", args: {}, problem: "bad json" }, "{document_id: 'log', start_line: 2, end_line: 2}"),
          withRaw(broken("f2"), "[1]"),
          withRaw(broken("f3"), "{{{"),
        ],
      },
      { text: "Line two (app.log L2)." },
    ],
    await withLog(),
  );
  await g.ask(
    "the nudge is used once: a later turn of problem calls runs as error answers",
    [{ text: "" }, { text: "", calls: [read(1, 3, "g1")] }, { text: "", calls: [broken("g2")] }, { text: "Done." }],
    await withLog(),
  );
  await g.ask(
    "calls written as text in every form the parser knows",
    [
      {
        text: [
          '<tool_call>{"name":"read_document","arguments":"[1]"}</tool_call>',
          "```json",
          JSON.stringify({ name: "read_document", arguments: lines(1, 2) }),
          "```",
          "```json",
          '{"no_name":1}',
          "```",
        ].join("\n"),
      },
      { text: `I will read more: ${JSON.stringify({ tool: "read_document", args: lines(3, 4) })}` },
      { text: JSON.stringify({ function: { name: "read_document", arguments: JSON.stringify(lines(5, 6)) } }) },
      {
        text: `<tool_call>${JSON.stringify([
          { name: "read_document", input: lines(7, 8) },
          { id: "own-id", name: " get_document_overview ", parameters: { document_id: "log" } },
        ])}</tool_call>`,
      },
      {
        text: `<tool_call>first {"name": !!} then ${JSON.stringify({ name: "read_document", arguments: lines(9, 9) })} thanks</tool_call> and <tool_call>${JSON.stringify({ name: "read_document", arguments: lines(10, 10) })}`,
      },
      { text: "Before <tool_call>not json at all</tool_call> after" },
    ],
    await withLog(),
  );
  await g.ask("a malformed nudge answered by an empty reply", [{ text: "", calls: [broken("q1")] }, { text: "" }], await withLog());
  await g.end();
});

test("10 the turn limit", async () => {
  const g = group("10-turn-limit");
  const one = { text: "", calls: [read(1, 3, "t1")] };
  await g.ask(
    "maxTurns 2 beside limits.toolTurns 5, the final answer not streamed",
    [one, { text: "Final (app.log L2)." }],
    { ...(await withLog()), maxTurns: 2, limits: { toolTurns: 5 } },
  );
  await g.ask("maxTurns 2.9, the final answer streamed", [one, { streamText: ["Fin", "al."] }], { ...(await withLog()), maxTurns: 2.9 });
  await g.ask(
    "maxTurns 1: the only turn is final, its call is never run",
    [one, { text: "I could not look." }],
    { ...(await withLog()), maxTurns: 1 },
  );
  await g.ask("limits.toolTurns 2", [one, { text: "Final (app.log L2)." }], { ...(await withLog()), limits: { toolTurns: 2 } });
  await g.ask("maxTurns 0.4 counts as 1", [{ text: "Only turn." }], { ...(await withLog()), maxTurns: 0.4 });
  await g.ask(
    "the final reply is a call written as text: a nudge, and the retried answer is not delivered",
    [one, { text: tag("read_document", lines(5, 6)) }, { text: "Answer after the nudge." }],
    { ...(await withLog()), maxTurns: 2 },
  );
  await g.ask(
    "the final reply has text and a call: the call is ignored",
    [one, { text: "Final with call.", calls: [read(5, 6, "t9")], finishReason: "tool_calls" }],
    { ...(await withLog()), maxTurns: 2 },
  );
  await g.ask("maxTurns that is no number: no turn at all", [], { ...(await withLog()), maxTurns: Number.NaN });
  await g.ask(
    "limits.callsPerTurn that is no number: no call runs",
    [{ text: "", calls: [read(1, 2, "c1"), read(3, 4, "c2")] }, { text: "Nothing ran." }],
    { ...(await withLog()), limits: { callsPerTurn: Number.NaN } },
  );
  await g.end();
});

test("20 the filter on streamed text", async () => {
  const g = group("20-stream-filter");
  const textCall = tag("read_document", lines(1, 3));
  const capitals = `<TOOL_CALL>${JSON.stringify({ name: "read_document", arguments: lines(1, 3) })}`;
  await g.ask(
    "text, a tag split over two pieces, text after it; then a held-back < that is let go at the end",
    [
      { streamText: ["Let me check. ", "<to", textCall.slice(3), " trailing"] },
      { streamText: ["The answer is 5 ", "<"] },
    ],
    await withLog(),
  );
  await g.ask(
    "a tag in capitals, in one piece with the text before it",
    [{ streamText: [`Look: ${capitals}`, "</TOOL_CALL>"] }, { text: "Done." }],
    await withLog(),
  );
  await g.ask(
    "pieces with < that are no tool tag",
    [{ streamText: ["a < b and ", "<b>bold</b>", " <t", "able> done"] }],
    await withLog(),
  );
  await g.ask(
    "the final turn is not filtered: a tag is delivered as text",
    [{ text: "", calls: [read(1, 3, "f1")] }, { streamText: ["Final ", textCall] }],
    { ...(await withLog()), maxTurns: 2 },
  );
  await g.ask(
    "text streamed before a native call, then an answer that is not streamed",
    [{ streamText: ["Let me read."], calls: [read(1, 3, "f1")] }, { text: "Answer after." }],
    await withLog(),
  );
  await g.ask(
    "empty pieces of thinking and text",
    [{ streamThinking: ["", "th", ""], streamText: ["", "Hi", ""] }],
    await withLog(),
  );
  await g.end();
});

test("23 replies that are not delivered", async () => {
  const g = group("23-delivery-gaps");
  await g.ask(
    "the nudge is used up, and the final reply is only a call written as text: the markup is the answer",
    [{ text: "" }, { text: "", calls: [read(1, 3, "a1")] }, { text: tag("read_document", lines(5, 6)) }],
    { ...(await withLog()), maxTurns: 2 },
  );
  await g.ask(
    "text streamed with a malformed call, then an answer that is not streamed: it never reaches onText",
    [{ streamText: ["Let me look. "], calls: [broken("b1")], finish: "malformed_call" }, { text: "Final answer." }],
    await withLog(),
  );
  await g.ask(
    "a streamed attempt fails and the retry is not streamed, with a file",
    [{ streamText: ["Hel"], throw: server() }, { text: "Hello world." }],
    await withLog(),
  );
  await g.ask(
    "the same with no file",
    [{ streamText: ["Hel"], throw: server() }, { text: "Hello world." }],
    { store: await storeWith(), documentIds: [], messages: user("Say hello") },
  );
  await g.end();
});
