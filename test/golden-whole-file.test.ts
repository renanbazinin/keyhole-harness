// Golden record of askWithHarness: analyze_whole_document, which reads a whole file in parts
// through the model's generateText.
import { test } from "vitest";
import type { ScriptedText } from "../src/testing/index.js";
import { call, read, storeWith, user } from "./helpers/fixtures.js";
import { fakeDate, group } from "./helpers/record.js";

fakeDate();

// A 40-line log as a card, read in parts of at most 700 tokens.
const withShort = async () => ({
  store: await storeWith("short"),
  documentIds: ["short"],
  messages: user("What failed?"),
  budget: { inlineTokens: 1_000, mapChunkTokens: 700 },
});
const analyze = (args: Record<string, unknown>, id: string) =>
  call("analyze_whole_document", { document_id: "short", task: "Summarize the errors", ...args }, id);

/** Answers each kind of prompt from the numbered lines inside it. */
function writer(request: { prompt: string }): ScriptedText {
  const numbered = [...request.prompt.matchAll(/^(\d+)\| \S+ (\w+) (.*)$/gm)].map(([, line, level, message]) => ({
    line: Number(line),
    level: String(level),
    words: String(message).split(" "),
  }));
  if (request.prompt.includes("List each matching item")) {
    const items = numbered.map(({ line, level, words }) =>
      JSON.stringify({ line, label: level.toLowerCase(), value: words[0], quote: words.slice(0, 4).join(" ") }),
    );
    return { text: [...items, '{"line": 999, "quote": "not in this part"}', "not json"].join("\n"), usage: { inputTokens: 120, outputTokens: 30 } };
  }
  if (request.prompt.includes("Write concise notes")) {
    const failed = numbered.filter(({ level }) => level === "ERROR");
    return {
      text: failed.length > 0 ? failed.map(({ line, words }) => `${words.join(" ")} (L${line}).`).join(" ") : "NOTHING RELEVANT",
      usage: { inputTokens: 100, cachedInputTokens: 10, outputTokens: 20, thoughtTokens: 5 },
    };
  }
  return { text: `Final summary: one payment failed (L29). ${"Detail. ".repeat(410)}`, usage: { inputTokens: 300, outputTokens: 400 } };
}

test("18 whole-file analysis", async () => {
  const g = group("18-whole-file");
  const model = { model: { generateText: writer } };
  const many = Array.from({ length: 13 }, (_, at) => `label ${at + 1}`);
  await g.ask(
    "an answer, then items; a third read, an empty task and too many labels; two more rounds so that the first two are replaced",
    [
      { text: "", calls: [analyze({}, "w1")] },
      { text: "", calls: [analyze({ output: "items", labels: ["error", "warn", "info"] }, "w2")] },
      { text: "", calls: [analyze({}, "w3"), analyze({ task: " " }, "w4"), analyze({ labels: many }, "w5")] },
      { text: "", calls: [read(1, 2, "w6", "short")] },
      { text: "", calls: [read(3, 4, "w7", "short")] },
      { text: "One payment failed (short.log L29)." },
    ],
    await withShort(),
    model,
  );
  await g.ask(
    "a call refused for its labels still uses up a read (limit 1.9 counts as 1)",
    [{ text: "", calls: [analyze({ labels: many }, "l1"), analyze({}, "l2")] }, { text: "Nothing." }],
    { ...(await withShort()), limits: { wholeDocumentReads: 1.9 } },
    model,
  );
  await g.ask(
    "items from the lines that match a filter: a stand-in would not be shorter, so the result stays",
    [
      { text: "", calls: [analyze({ output: "items", lines_matching: { query: "WARN|ERROR", mode: "regex", context_lines: 1 } }, "f1")] },
      { text: "", calls: [read(1, 2, "f2", "short")] },
      { text: "", calls: [read(3, 4, "f3", "short")] },
      { text: "Twelve lines." },
    ],
    await withShort(),
    model,
  );
  await g.ask(
    "wholeDocumentAnalysis false: the tool is not declared, a call to it runs all the same; a signal reaches generateText",
    [{ text: "", calls: [analyze({}, "n1")] }, { text: "One payment failed (short.log L29)." }],
    { ...(await withShort()), wholeDocumentAnalysis: false, signal: new AbortController().signal },
    model,
  );
  await g.ask(
    "a model without generateText: the card still offers the whole read",
    [{ text: "", calls: [analyze({}, "g1")] }, { text: "Not possible." }],
    await withShort(),
  );
  await g.ask(
    "maxMapChunks 1: the card says too large, the tool is not declared, a call is refused",
    [{ text: "", calls: [analyze({}, "c1")] }, { text: "Too large." }],
    { ...(await withShort()), budget: { inlineTokens: 1_000, mapChunkTokens: 700, maxMapChunks: 1 } },
    model,
  );
  await g.ask(
    "a generateText that reports no usage adds nothing to the usage",
    [{ text: "", calls: [analyze({}, "u1")] }, { text: "One payment failed (short.log L29)." }],
    await withShort(),
    { model: { generateText: (request) => writer(request).text ?? "" } },
  );
  await g.ask(
    "a generateText that reports only cached and thought tokens",
    [{ text: "", calls: [analyze({}, "k1")] }, { text: "One payment failed (short.log L29)." }],
    await withShort(),
    { model: { generateText: (request) => ({ text: writer(request).text, usage: { cachedInputTokens: 7, thoughtTokens: 3 } }) } },
  );
  await g.ask(
    "limits.maxRequests 1 is not looked at: the read still makes all its requests",
    [{ text: "", calls: [analyze({}, "q1")] }, { text: "One payment failed (short.log L29)." }],
    { ...(await withShort()), limits: { maxRequests: 1 } },
    model,
  );
  await g.ask(
    "the first part fails",
    [{ text: "", calls: [analyze({}, "p1")] }, { text: "One payment failed (short.log L29)." }],
    await withShort(),
    { model: { generateText: (request, index) => (index === 0 ? { throw: new Error("part exploded") } : writer(request)) } },
  );
  await g.end();
});
