// Direct tests of the pure rule functions, against golden files: one line for what goes in, the
// next for what comes out. For the arms that asks through the loop cannot reach.
import { expect, test, vi } from "vitest";
import {
  alreadyShown,
  BUILTIN_DECLARATIONS,
  createDocumentTools,
  detectLanguageDirective,
  evidenceOf,
  failureKind,
  fitAnswer,
  ingestDocument,
  maskToolRounds,
  MemoryDocumentStore,
  planDocuments,
  renderToolGuide,
  repeatedFailureHint,
  resolveBudget,
  stubResult,
  toolCallKey,
  toolResultSummary,
  type GenerateText,
  type HarnessToolSet,
  type ModelMessage,
  type ToolCall,
  type ToolResult,
} from "../src/index.js";
import { call, fixture, storeWith, tool } from "./helpers/fixtures.js";
import { capture, Mark, plain, Prompt, type Line } from "./helpers/golden.js";
import { expectGolden } from "./helpers/golden-store.js";

/** Collects the cases of one golden file. */
function sheet(name: string, scrub: readonly string[] = []) {
  const lines: (Line | string)[] = [];
  const shown = (value: unknown) => capture(value, { scrub });
  return {
    title(text: string): void {
      lines.push(...(lines.length > 0 ? [""] : []), `== ${text}`);
    },
    /** One case: the arguments, then what the function gives for them, or what it throws. */
    row<A extends unknown[], R>(label: string, run: (...args: A) => R, ...args: A): R | undefined {
      lines.push({ text: label, values: args.map(shown) });
      try {
        const out = run(...args);
        lines.push({ text: "  ->", values: [shown(out)] });
        return out;
      } catch (error) {
        lines.push(`  -> throws ${(error as Error).name}: ${(error as Error).message}`);
        return undefined;
      }
    },
    note(text: string, ...values: unknown[]): void {
      lines.push({ text, values: values.map(shown) });
    },
    end: () => expectGolden(name, lines),
  };
}

/** The text a function gives, marked as prompt text: the golden file refers to the store for it. */
const asPrompt =
  <A extends unknown[]>(run: (...args: A) => string) =>
  (...args: A): Prompt =>
    new Prompt(run(...args));

const list = <T>(length: number, item: (at: number) => T): T[] => Array.from({ length }, (_, at) => item(at));
const onLog = { document_id: "log" };
/** Makes a result long enough to get a stand-in (450 characters of JSON). */
const PAD = "p".repeat(450);

test("evidence and stand-ins", async () => {
  const s = sheet("rules-evidence-standins");
  const readCall = call("read_document", { ...onLog, start_line: 3, end_line: 9 }, "c1");
  const searchCall = call("search_document", { ...onLog, query: "ERROR", mode: "exact" }, "c2");
  const overviewCall = call("get_document_overview", onLog);
  const tableCall = call("aggregate_table", { document_id: "csv" });
  const wholeCall = call("analyze_whole_document", { ...onLog, task: "List the errors" });
  const toyCall = call("toy", {});

  s.title("evidenceOf(call, result)");
  const numbered = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, i) => `${from + i}| line ${from + i}`);
  s.row("read, the lines its text shows", evidenceOf, readCall, { document: "app.log", lines: "3-9", total_lines: 160, content: numbered(3, 9).join("\n") });
  s.row("read cut short: only the lines its text shows, not its range", evidenceOf, readCall, { document: "app.log", lines: "3-9", total_lines: 160, content: "3| line 3\n4| li" });
  s.row("read, text with no numbered line", evidenceOf, readCall, { document: "app.log", lines: "3-9", total_lines: 160, content: "..." });
  s.row("read, one line as a number; no call id, no document name", evidenceOf, call("read_document", onLog), { lines: 7 });
  s.row("read, one line as text", evidenceOf, call("read_document", onLog), { lines: " 5 " });
  s.row("read, a range that runs backwards", evidenceOf, call("read_document", onLog), { lines: "9-3" });
  s.row("read, lines that are no range", evidenceOf, call("read_document", onLog), { lines: "x" });
  s.row("no document_id", evidenceOf, call("read_document", {}), { lines: "1-2" });
  s.row("an empty document_id", evidenceOf, call("read_document", { document_id: "" }), { lines: "1-2" });
  s.row("a document_id that is no string", evidenceOf, call("read_document", { document_id: 7 }), { lines: "1-2" });
  s.row("a result with an error", evidenceOf, readCall, { error: "failed" });
  s.row("a result with an error that is no string", evidenceOf, readCall, { error: 404, lines: "1-2" });
  s.row("a stand-in", evidenceOf, readCall, { dropped: true, lines: "1-2" });
  s.row("search, matches with lines around them", evidenceOf, searchCall, {
    document: "app.log",
    mode: "exact",
    total_matching_lines: 5,
    matches: [
      { line: 29, text: "a", before: ["x"], after: ["y", "z"] },
      { line: 1, text: "b", before: ["x", "y"] },
      { line: "58", text: "c" },
      { text: "d" },
      { line: 30, text: "e" },
    ],
  });
  s.row("search, passages; a query and a mode that are no strings", evidenceOf, call("search_document", { ...onLog, query: 5 }), {
    document: "app.log",
    mode: 7,
    passages: [{ from: 5, to: 9 }, { lines: "20-22" }, { lines: 12 }, { lines: "9-3" }, { from: "1", to: 2 }, {}],
  });
  s.row("search, grouped counts: no lines", evidenceOf, searchCall, { document: "app.log", mode: "regex", group_by: "hour", total_matching_lines: 9, groups: [] });
  s.row("overview: the head and tail it shows", evidenceOf, overviewCall, { document: "app.log", lines: 160, head: numbered(1, 12), tail: numbered(153, 160) });
  s.row("overview of a short file: head only", evidenceOf, overviewCall, { document: "app.log", lines: 5, head: numbered(1, 5) });
  s.row("overview with no head or tail", evidenceOf, overviewCall, { document: "app.log", lines: 160 });
  s.row("analyze, items", evidenceOf, wholeCall, { items: [{ line: 29 }, { line: 0 }, { line: 1.5 }, { line: "7" }, {}, { line: 30 }, { line: 3 }] });
  s.row("analyze, an answer; a task that is no string", evidenceOf, call("analyze_whole_document", { ...onLog, task: 5 }), { answer: "text" });
  s.row("aggregate, groups with lines and a header line", evidenceOf, tableCall, {
    document: "orders.csv",
    header_line: 1,
    groups: [{ lines: [2, 3, "4", 9] }, { lines: "5" }, {}],
  });
  s.row("aggregate, header line 0 and no groups", evidenceOf, tableCall, { header_line: 0 });
  s.row("any other tool with a document_id", evidenceOf, call("toy", { document_id: "virtual" }, "c9"), { document: "virtual.txt", lines: "1-2" });

  s.title("stubResult(call, result)");
  const bigRead = { document: "app.log", lines: "1-40", total_lines: 160, content: PAD };
  s.row("read", stubResult, readCall, bigRead);
  s.row("read, a result that was cut: nothing of it is kept", stubResult, readCall, { truncated: true, partial: PAD, note: "Result cut to size limit." });
  s.row("a result of 449 characters", stubResult, toyCall, { x: "a".repeat(441) });
  s.row("a result of 450 characters", stubResult, toyCall, { x: "a".repeat(442) });
  s.row("a result with an error", stubResult, readCall, { error: "failed", content: PAD });
  s.row("a stand-in", stubResult, readCall, { dropped: true, content: PAD });
  s.row("search, 45 matches and a query of 200 characters", stubResult, call("search_document", { ...onLog, query: "q".repeat(200) }), {
    document: "app.log",
    mode: "exact",
    query: "q".repeat(200),
    total_matching_lines: 45,
    matches: list(45, (at) => ({ line: at * 2 + 1, text: "t" })),
  });
  s.row("search, passages", stubResult, call("search_document", { ...onLog, query: "slow" }), {
    document: "app.log",
    mode: "keywords",
    query: "slow",
    passages: [{ from: 5, to: 9, score: 1.5, text: PAD }],
  });
  const groups = (count: number) => list(count, (at) => ({ key: `group ${at}`, count: at, first_line: at + 1, last_line: at + 2 }));
  const grouped = (count: number) => ({ document: "app.log", mode: "regex", query: "x", group_by: "capture", total_matching_lines: 99, total_groups: count, groups: groups(count) });
  s.row("search, 12 groups: the stand-in would not be shorter", stubResult, searchCall, grouped(12));
  s.row("search, 25 groups", stubResult, searchCall, grouped(25));
  s.row("aggregate, 25 groups", stubResult, tableCall, {
    document: "orders.csv",
    table: "1",
    columns: ["region", "amount"],
    header_line: 1,
    rows_read: 260,
    rows_matched: 250,
    total_groups: 25,
    groups: list(25, (at) => ({ key: [`region ${at}`], count: at, lines: [at + 2] })),
  });
  s.row("aggregate, none of the usual fields", stubResult, tableCall, { rows: PAD });
  const items = list(20, (at) => ({ line: at + 1, label: "error", quote: `quote number ${at}` }));
  s.row("analyze, 20 items", stubResult, wholeCall, { document: "app.log", total_items: 20, counts_by_label: { error: 20 }, items, unverified_items: 0, parts_read: 1 });
  s.row("analyze, items without counts", stubResult, wholeCall, { total_items: 20, items: PAD });
  s.row("analyze, an answer of 3,000 characters", stubResult, wholeCall, { document: "app.log", answer: "word ".repeat(600), parts_read: 3, relevant_parts: 1 });
  s.row("analyze, a short answer", stubResult, wholeCall, { document: "app.log", answer: "Short.", parts_read: 3, notes: PAD });
  s.row("analyze, no answer", stubResult, wholeCall, { notes: PAD });
  s.row("overview", stubResult, overviewCall, { document: "app.log", format: "log", lines: 160, head: [PAD] });
  s.row("another tool", stubResult, toyCall, { document: "virtual.txt", rows: PAD });
  s.row("another tool, no document name", stubResult, toyCall, { rows: PAD });

  s.title("maskToolRounds(messages, keepFullRounds)");
  const round = (raw: string, ...answers: Array<{ call: ToolCall; result: ToolResult }>): ModelMessage => ({
    role: "tools",
    calls: answers.map((answer) => answer.call),
    answers,
    raw,
  });
  const messages: ModelMessage[] = [
    { role: "user", parts: [{ text: "Question" }] },
    round("r1", { call: readCall, result: bigRead }, { call: toyCall, result: { value: 1 } }),
    { role: "assistant", parts: [{ text: "Answer" }] },
    // Shorter as a stand-in, but not fewer tokens: left as it is.
    round("r2", { call: toyCall, result: { rule: "-".repeat(460) } }),
    round("r3", { call: readCall, result: { error: "failed" } }),
    round("r4", { call: toyCall, result: { document: "virtual.txt", rows: PAD } }),
    round("r5", { call: overviewCall, result: { document: "app.log", format: "log", lines: 160, head: [PAD] } }),
  ];
  const before = plain(capture(messages));
  s.note("the messages", messages);
  const mask = (label: string, ...keep: [] | [number]) => {
    const out = maskToolRounds(messages, ...keep);
    s.note(label);
    s.note("  ->", out);
    // Messages that are not changed are passed on as the same objects, in a new array.
    expect(out.messages).not.toBe(messages);
    out.messages.forEach((message, at) => {
      if (out.maskedRoundIndices.has(at)) expect(message).not.toBe(messages[at]);
      else expect(message).toBe(messages[at]);
    });
    return out;
  };
  mask("one argument: the two newest rounds stay");
  mask("2", 2);
  mask("1", 1);
  mask("0", 0);
  mask("1.9 counts as 1", 1.9);
  mask("-1 counts as 0", -1);
  mask("99", 99);
  mask("NaN: nothing is replaced", Number.NaN);
  s.row("no messages", maskToolRounds, [], 2);
  expect(plain(capture(messages))).toBe(before);
  await s.end();
});

test("repeated calls, failures, size limits, summaries, language", async () => {
  const s = sheet("rules-calls-and-results");

  s.title("toolCallKey(name, args)");
  const key = (label: string, name: string, args: Record<string, unknown>) => s.row(label, toolCallKey, name, args);
  const query = { ...onLog, query: "ERROR" };
  key("search with only a query", "search_document", query);
  key("search with every argument", "search_document", {
    ...query,
    mode: "regex",
    from_line: 5,
    to_line: 90,
    order: "last",
    group_by: "hour",
    case_sensitive: true,
    whole_word: "1",
    context_lines: 2,
    max_results: 7,
  });
  key("search, flags as text and as a number", "search_document", { ...query, case_sensitive: " TRUE ", whole_word: 1 });
  key("search, flags that do not count", "search_document", { ...query, case_sensitive: "yes", whole_word: 2 });
  key("search, an unknown mode counts as keywords", "search_document", { ...query, mode: "fuzzy" });
  key("search, group_by none", "search_document", { ...query, group_by: "none" });
  key("search, an unknown group_by", "search_document", { ...query, group_by: "weekday" });
  key("search, a blank query", "search_document", { ...onLog, query: " " });
  key("search, a query that is no string", "search_document", { ...onLog, query: 5 });
  key("read", "read_document", { ...onLog, start_line: 5, end_line: 9 });
  key("read, lines as text: another key than the numbers", "read_document", { ...onLog, start_line: "5", end_line: "9" });
  key("read without lines", "read_document", onLog);
  key("overview: other arguments do not count", "get_document_overview", { ...onLog, extra: 1 });
  key("aggregate with nothing", "aggregate_table", { document_id: "csv" });
  key("aggregate, arguments in loose forms", "aggregate_table", {
    document_id: "csv",
    metrics: "count",
    group_by: ["region", 2],
    filters: { column: "region", op: "=", value: 5 },
    order_by: "key",
    limit: "3",
    header_rows: "2",
    table: " 1 ",
  });
  key("aggregate, filters with a text value, with no value and with a column number", "aggregate_table", {
    document_id: "csv",
    filters: [{ column: "region", op: "=", value: "north" }, { column: 4, op: "not_empty" }, { column: "amount", op: ">", value: null }],
  });
  key("aggregate, a filter with an unknown op", "aggregate_table", { document_id: "csv", filters: [{ column: "region", op: "bogus" }] });
  key("aggregate, a filter that is null", "aggregate_table", { document_id: "csv", filters: [null] });
  key("aggregate, metrics that are no strings", "aggregate_table", { document_id: "csv", metrics: [{ bad: true }] });
  key("analyze: no key", "analyze_whole_document", { ...onLog, task: "x" });
  key("another tool: no key", "toy", onLog);
  key("no document_id", "read_document", { start_line: 1 });
  key("a document_id that is no string", "read_document", { document_id: 5 });

  s.title("alreadyShown(call, earlier)");
  const reading = (from: unknown, to?: unknown) => ({ name: "read_document", args: { ...onLog, start_line: from, ...(to !== undefined ? { end_line: to } : {}) } });
  const readResult = (lines: unknown, more: ToolResult = {}): ToolResult => ({ document: "app.log", lines, total_lines: 160, content: "...", ...more });
  const firstRead = { call: reading(1, 40), result: readResult("1-40") };
  const lastRead = { call: reading(150, 160), result: readResult("150-160") };
  s.row("read inside what was shown", alreadyShown, reading(5, 10), firstRead);
  s.row("read that goes past what was shown", alreadyShown, reading(30, 60), firstRead);
  s.row("read that starts before what was shown", alreadyShown, reading(140, 155), lastRead);
  s.row("read of the last 3 lines when the end was shown", alreadyShown, reading(-3), lastRead);
  s.row("read past the end of the file when the end was shown", alreadyShown, reading(155, 9999), lastRead);
  s.row("read that starts past the end of the file", alreadyShown, reading(999), lastRead);
  s.row("read, lines as text", alreadyShown, reading("5", "10"), firstRead);
  s.row("read, a start that is no number counts as line 1", alreadyShown, reading("x", 10), firstRead);
  s.row("read of the last 8 lines with an end line given", alreadyShown, reading(-8, 155), lastRead);
  s.row("read, the earlier result has no document name", alreadyShown, reading(5, 10), { call: reading(1, 40), result: { lines: "1-40", total_lines: 160 } });
  s.row("read, the earlier lines are no range", alreadyShown, reading(5, 10), { call: reading(1, 40), result: readResult("x") });
  s.row("read, the earlier result has no total", alreadyShown, reading(5, 10), { call: reading(1, 40), result: { document: "app.log", lines: "1-40" } });
  s.row("another tool", alreadyShown, { name: "get_document_overview", args: onLog }, firstRead);
  s.row("another document", alreadyShown, { name: "read_document", args: { document_id: "csv", start_line: 5 } }, firstRead);
  for (const [why, more] of Object.entries({
    "a stand-in": { dropped: true },
    "itself a pointer": { already_shown: true },
    "an error": { error: "failed" },
    "cut": { truncated: true },
    "shortened, by its note": { note: "Showing lines 1-33 to fit size limit. Continue from start_line 34." },
    "stopped early, by its note": { note: "The scan stopped early." },
  })) {
    s.row(`the earlier result is ${why}`, alreadyShown, reading(5, 10), { call: reading(1, 40), result: readResult("1-40", more) });
  }
  s.row("the earlier result has another note", alreadyShown, reading(5, 10), { call: reading(1, 40), result: readResult("1-40", { note: "Tail of the file." }) });
  const searching = (args: Record<string, unknown> = {}) => ({ name: "search_document", args: { ...query, mode: "exact", ...args } });
  const found = { document: "app.log", mode: "exact", query: "ERROR", total_matching_lines: 5, matches: [] };
  s.row("the same search", alreadyShown, searching(), { call: searching(), result: found });
  s.row("the same search, which stopped early by its flag", alreadyShown, searching(), { call: searching(), result: { ...found, stopped_early: true } });
  s.row("a search with another limit", alreadyShown, searching({ max_results: 3 }), { call: searching(), result: found });
  s.row("a search without a query", alreadyShown, { name: "search_document", args: onLog }, { call: { name: "search_document", args: onLog }, result: found });
  s.row("the same overview", alreadyShown, { name: "get_document_overview", args: onLog }, { call: { name: "get_document_overview", args: onLog }, result: { document: "app.log", lines: 160 } });
  s.row(
    "an aggregate that means the same in another form",
    alreadyShown,
    { name: "aggregate_table", args: { document_id: "csv", metrics: "count" } },
    { call: { name: "aggregate_table", args: { document_id: "csv", metrics: ["count"], limit: 50 } }, result: { document: "orders.csv", rows_matched: 260 } },
  );
  s.row("the same analyze", alreadyShown, { name: "analyze_whole_document", args: { ...onLog, task: "x" } }, { call: { name: "analyze_whole_document", args: { ...onLog, task: "x" } }, result: { answer: "a" } });
  s.row("the same call of another tool", alreadyShown, { name: "toy", args: onLog }, { call: { name: "toy", args: onLog }, result: { output: 1 } });

  s.title("failureKind(call) and repeatedFailureHint(call)");
  for (const tried of [
    { name: "search_document", args: { mode: "regex" } },
    { name: "search_document", args: { mode: "exact" } },
    { name: "search_document", args: {} },
    { name: "search_document", args: { mode: "fuzzy" } },
    { name: "read_document", args: { mode: "regex" } },
    { name: "toy", args: {} },
  ]) {
    s.row("failureKind", failureKind, tried);
    s.row("repeatedFailureHint", repeatedFailureHint, tried);
  }

  s.title("fitAnswer(result, limit)");
  const small = { answer: "Short.", items: [1, 2] };
  expect(s.row("under the limit: the same object", fitAnswer, small, 200)).toBe(small);
  s.row("a long answer", fitAnswer, { answer: "word ".repeat(100), source: "toy" }, 200);
  s.row("an answer beside a field that alone is too long", fitAnswer, { answer: "Short.", blob: "b".repeat(400) }, 200);
  s.row("items, with a note of their own", fitAnswer, { note: "All items.", items: list(30, (at) => ({ at, text: `item number ${at}` })) }, 300);
  s.row("items of which not one fits", fitAnswer, { items: [{ text: "t".repeat(400) }, { text: "u" }] }, 200);
  s.row("items and matches: the items are the list that is shortened", fitAnswer, { matches: list(3, (at) => ({ line: at })), items: list(20, (at) => ({ at, text: "some text" })) }, 300);
  const around = (line: number, width: number) => ({
    line,
    text: `match on line ${line}`,
    before: list(4, (at) => `before ${line}.${at} ${"b".repeat(width)}`),
    after: list(4, (at) => `after ${line}.${at} ${"a".repeat(width)}`),
  });
  s.row("2 matches with lines around them: the outer lines go first", fitAnswer, { total_matching_lines: 2, note: "Two.", matches: [around(10, 20), around(50, 20)] }, 500);
  s.row("30 matches: the last ones go, and a place to go on from is named", fitAnswer, { total_matching_lines: 30, matches: list(30, (at) => ({ line: at + 1, text: `match number ${at}` })) }, 300);
  s.row("30 matches without a total", fitAnswer, { matches: list(30, (at) => ({ line: at + 1, text: `match number ${at}` })) }, 300);
  s.row("30 matches and a total of 3: no place to go on from", fitAnswer, { total_matching_lines: 3, matches: list(30, (at) => ({ line: at + 1, text: `match number ${at}` })) }, 300);
  s.row("30 matches without line numbers: no place to go on from", fitAnswer, { matches: list(30, (at) => ({ text: `match number ${at}` })) }, 300);
  s.row("5 matches with lines around them: down to one match, then its lines", fitAnswer, { total_matching_lines: 5, matches: list(5, (at) => around(at * 10 + 10, 40)) }, 300);
  s.row("one match that is too long by itself", fitAnswer, { total_matching_lines: 1, matches: [{ line: 1, text: "t".repeat(500) }] }, 300);
  s.row("no match and a field that is too long", fitAnswer, { matches: [], blob: "b".repeat(500) }, 300);
  s.row("passages", fitAnswer, { passages: list(20, (at) => ({ from: at * 10 + 1, to: at * 10 + 5, text: `passage number ${at}` })) }, 300);
  s.row("groups", fitAnswer, { groups: list(40, (at) => ({ key: `group ${at}`, count: at })) }, 300);
  s.row("no list and no answer", fitAnswer, { blob: "b".repeat(1_000) }, 300);
  s.row("a limit of 120: cut once, to 98 characters, which with its note is longer than the limit", fitAnswer, { blob: "b".repeat(1_000) }, 120);

  s.title("toolResultSummary(result)");
  for (const result of [
    { error: "No such column." },
    { error: 404 },
    { total_matching_lines: 1 },
    { total_matching_lines: 2 },
    { total_matching_lines: 1_234, total_groups: 1 },
    { total_matching_lines: 0, total_groups: 3 },
    { passages: [1] },
    { passages: [1, 2] },
    { rows_matched: 1 },
    { rows_matched: 12_345, total_groups: 2 },
    { total_items: 1 },
    { total_items: 50 },
    { parts_read: 1 },
    { parts_read: 3 },
    { lines: "5-9" },
    { lines: 160 },
    { output: null },
    { value: 1 },
    { total_matching_lines: 2, passages: [1], rows_matched: 3, total_items: 4, parts_read: 5, lines: "1-2", output: 1 },
  ] as ToolResult[]) {
    s.row("summary of", toolResultSummary, result);
  }

  s.title("detectLanguageDirective(text)");
  for (const [language, text] of Object.entries({
    empty: "",
    blank: "  \n ",
    English: "How many errors are there?",
    "accented Latin": "¿Qué tal está?",
    Hebrew: "מה נשמע",
    "Hebrew with English": "מה זה README",
    Arabic: "مرحبا",
    Persian: "چطوری",
    Russian: "Привет",
    Ukrainian: "Привіт",
    Chinese: "你好吗",
    Japanese: "こんにちは",
    Korean: "안녕하세요",
    "Chinese with English": "你好 README",
    Greek: "γεια",
    digits: "12345",
  })) {
    s.row(language, asPrompt(detectLanguageDirective), text);
  }
  await s.end();
});

test("budget, plan and tool guide", async () => {
  const s = sheet("rules-budget-plan");

  s.title("resolveBudget(budget, limits)");
  const budget = (label: string, ...args: Parameters<typeof resolveBudget>) => s.row(label, resolveBudget, ...args);
  const given = { contextTokens: 32_768, inlineTokens: 20_000, reservedTokens: 6_000, mapChunkTokens: 9_000, toolResultCharacters: 12_000 };
  budget("nothing given");
  budget("an empty budget and empty limits", {}, {});
  budget("a model window of 4,096", undefined, { contextTokens: 4_096 });
  budget("a model window of 4,096.9 and a model request limit", {}, { contextTokens: 4_096.9, maxRequestBytes: 500_000 });
  budget("model limits above the defaults", {}, { contextTokens: 100_000, maxRequestBytes: 9_000_000 });
  budget("model limits that are no positive numbers", {}, { contextTokens: 0, maxRequestBytes: Number.NaN });
  budget("a model window of 1,000", {}, { contextTokens: 1_000 });
  budget("a given window of 2,048", { contextTokens: 2_048 });
  budget("given fields, taken as they are", given);
  budget("the same given fields under a model window of 8,192: fitted to it", given, { contextTokens: 8_192 });
  budget("every field given", { ...given, maxMapChunks: 5, maxRequestBytes: 1_000 });
  budget("fractions are cut off: 0.5 becomes 0", { inlineTokens: 0.5, maxMapChunks: 0.5, toolResultCharacters: 900.9 });
  budget("a field that is undefined is not given", { contextTokens: undefined });
  // Of two bad fields, the one that is checked first is named, whatever the order they are given in.
  budget("two bad fields: inlineTokens before contextTokens", { contextTokens: 0, inlineTokens: -5 });
  budget("two bad fields: contextTokens before reservedTokens", { reservedTokens: -1, contextTokens: Number.NaN });
  budget("two bad fields: reservedTokens before toolResultCharacters", { toolResultCharacters: 0, reservedTokens: Number.POSITIVE_INFINITY });
  budget("two bad fields: toolResultCharacters before mapChunkTokens", { mapChunkTokens: -1, toolResultCharacters: "3200" as unknown as number });
  budget("two bad fields: mapChunkTokens before maxMapChunks", { maxMapChunks: -1, mapChunkTokens: null as unknown as number });
  budget("two bad fields: maxMapChunks before maxRequestBytes", { maxRequestBytes: -1, maxMapChunks: -2 });
  budget("a window of 0.5 becomes 0: the reserve does not fit", { contextTokens: 0.5 });
  budget("a reserve as large as the window", { reservedTokens: 8_192 });
  budget("parts as large as the window", { mapChunkTokens: 8_192 });
  budget("a model window of 1", {}, { contextTokens: 1 });

  s.title("planDocuments(documents, budget)");
  const [log, csv, md, notes, sales, empty, short] = await Promise.all((["log", "csv", "md", "notes", "sales", "empty", "short"] as const).map(fixture));
  const plan = (label: string, ...args: Parameters<typeof planDocuments>) => {
    s.note(label);
    s.note("  ->", planDocuments(...args));
  };
  plan("every fixture, the default budget", [log!, csv!, md!, notes!, sales!, empty!], resolveBudget());
  plan("two small files, inlineTokens 30: both are cards", [notes!, sales!], resolveBudget({ inlineTokens: 30 }));
  plan("two small files, and 1,690 tokens already used in a window of 2,300", [notes!, sales!], resolveBudget({ contextTokens: 2_300 }), { tokens: 1_690 });
  plan("descriptions in place of documents: no text to put inline", [notes!.meta, log!.meta], resolveBudget());
  plan("a file of 3 parts with maxMapChunks 1: too large to read whole", [short!], resolveBudget({ inlineTokens: 1_000, mapChunkTokens: 700, maxMapChunks: 1 }));
  plan("no documents", [], resolveBudget());

  s.title("renderToolGuide(searchable, options)");
  const echo = tool("echo", () => ({ output: "" }));
  const wordy = tool("wordy", () => ({ output: "" }));
  wordy.declaration.description = `A description of 200 characters. ${"d".repeat(167)}`;
  const guide = (label: string, ...args: Parameters<typeof renderToolGuide>) => {
    s.note(label);
    s.note("  ->", asPrompt(renderToolGuide)(...args));
  };
  guide("nothing at all", []);
  guide("no file, an empty list of extra tools", [], { extraTools: [] });
  guide("one card", [log!.meta]);
  guide("two cards, tables, whole reads, two extra tools", [log!.meta, csv!.meta], { hasTables: true, hasWholeRead: true, extraTools: [echo, wordy] });
  guide("one card and an extra tool", [log!.meta], { extraTools: [echo] });
  guide("no card, tables", [], { hasTables: true });
  guide("no card, tables and an extra tool", [], { hasTables: true, hasWholeRead: true, extraTools: [echo] });
  guide("extra tools only", [], { extraTools: [echo, wordy] });
  await s.end();
});

test("createDocumentTools", async () => {
  // The wording of the engine for a regex that does not compile and for reading from undefined.
  const messageOf = (run: () => unknown): string => {
    try {
      run();
    } catch (error) {
      return (error as Error).message;
    }
    return "";
  };
  const badRegex = messageOf(() => new RegExp("("));
  const lengthOfUndefined = messageOf(() => (undefined as unknown as string).length);
  expect(badRegex).not.toBe("");
  expect(lengthOfUndefined).not.toBe("");
  const s = sheet("rules-document-tools", [badRegex, lengthOfUndefined]);

  const store = await storeWith("log", "csv", "md", "short");
  const put = async (id: string, name: string, text: string) => store.put(await ingestDocument({ id, name, text }));
  await put("wide", "wide.txt", `${"w".repeat(1_500)}\nsecond line`);
  await put("pair", "pair.txt", `${"a".repeat(300)}\n${"b".repeat(300)}`);
  // One more distinct value than the 10,000 that searches and tables count apart.
  await put("keys", "keys.csv", ["name,value", ...list(10_001, (at) => `key ${at + 1},${at + 1}`)].join("\n"));
  const hollow = await fixture("empty");
  await store.put({ ...hollow, meta: { ...hollow.meta, id: "hollow", name: "hollow.txt", lines: 0 } });
  const ids = ["log", "csv", "md", "short", "wide", "pair", "keys", "hollow"];
  const budget = resolveBudget({ inlineTokens: 1_000, mapChunkTokens: 700 });
  const generate: GenerateText = async ({ prompt, onUsage }) => {
    onUsage?.({ inputTokens: 10, outputTokens: 2 });
    if (prompt.includes("List each matching item")) {
      return prompt.includes("13| ") ? '{"line": 13, "label": "warn", "quote": "slow query took"}' : "NOTHING RELEVANT";
    }
    if (prompt.includes("Write concise notes")) return prompt.includes("ERROR") ? "A payment failed (L29)." : "NOTHING RELEVANT";
    return "A".repeat(13_000);
  };
  const echo = tool("echo", (args) => ({ output: `echo:${String(args.text)}` }), (args) => `Echo\n\t${String(args.text)}`);

  s.title("declarations for every combination of options");
  const own = [...Object.values(BUILTIN_DECLARATIONS), echo.declaration];
  for (const hasSearchable of [undefined, true, false]) {
    for (const documentIds of [[], ["log"]]) {
      for (const hasTables of [undefined, true]) {
        for (const withGenerate of [false, true]) {
          for (const wholeReads of [undefined, false, true]) {
            for (const extraTools of [undefined, [echo]]) {
              const { declarations } = createDocumentTools({ store, documentIds, budget, hasSearchable, hasTables, wholeReads, extraTools, ...(withGenerate ? { generate } : {}) });
              // The declarations are the package's own objects and the extra tool's own object.
              for (const declaration of declarations) expect(own).toContain(declaration);
              s.note(
                `hasSearchable=${hasSearchable} documentIds=${documentIds.length} hasTables=${hasTables} generate=${withGenerate} wholeReads=${wholeReads} extraTools=${extraTools?.length ?? "undefined"}: ${declarations.map((declaration) => declaration.name).join(" ") || "(none)"}`,
              );
            }
          }
        }
      }
    }
  }

  const usage: unknown[] = [];
  const tools = createDocumentTools({
    store,
    documentIds: ids,
    budget,
    generate,
    extraTools: [echo],
    maxWholeDocumentReads: 99,
    onWholeReadUsage: (used) => usage.push(used),
  });
  const describeWith = (set: HarnessToolSet) => (name: string, args: Record<string, unknown>) => set.describe(name, args);
  const runOn =
    (set: HarnessToolSet) =>
    async (label: string, name: string, args: Record<string, unknown>, limits?: { maxResultCharacters?: number; maxRequests?: number }) => {
      s.note(label, name, args, ...(limits ? [limits] : []));
      const out = await set.execute(name, args, limits);
      s.note("  ->", out);
      return out;
    };
  const run = runOn(tools);

  s.title("has(name)");
  for (const name of [...Object.values(BUILTIN_DECLARATIONS).map((declaration) => declaration.name), "echo", "nope"]) s.note(`${name}: ${tools.has(name)}`);

  s.title("describe(name, args)");
  const describe = (name: string, args: Record<string, unknown>) => s.row("describe", describeWith(tools), name, args);
  describe("read_document", { ...onLog, start_line: 5, end_line: 9 });
  describe("search_document", { ...onLog, query: "ERROR", mode: "regex" });
  describe("search_document", onLog);
  describe("get_document_overview", onLog);
  describe("aggregate_table", { document_id: "csv" });
  describe("analyze_whole_document", onLog);
  describe("read_document", {});
  describe("read_document", { document_id: 5, start_line: -3 });
  describe("read_document", { document_id: "unknown", end_line: 9 });
  describe("echo", { text: "hello" });
  describe("nope", {});
  describe("multi\nline\ttool", {});

  s.title("execute(name, args, limits)");
  await run("read", "read_document", { ...onLog, start_line: 28, end_line: 30 });
  s.row("the file name is known from now on", describeWith(tools), "read_document", onLog);
  await run("read, the last 2 lines", "read_document", { ...onLog, start_line: -2 });
  await run("read, a limit of 100 characters counts as 500", "read_document", { ...onLog, start_line: 1, end_line: 40 }, { maxResultCharacters: 100 });
  await run("read, a limit above the budget's counts as the budget's", "read_document", { ...onLog, start_line: 1, end_line: 60 }, { maxResultCharacters: 1e9 });
  await run("read, a limit that is no number", "read_document", { ...onLog, start_line: 1, end_line: 2 }, { maxResultCharacters: Number.NaN });
  await run("read, one line that is too long: cut inside the line, without a note", "read_document", { document_id: "wide", start_line: 1, end_line: 1 }, { maxResultCharacters: 500 });
  await run("read, two lines of which the first is too long: lines says 1-2", "read_document", { document_id: "wide", start_line: 1, end_line: 2 }, { maxResultCharacters: 500 });
  await run("read, two lines of which only the first fits: one line alone is never tried", "read_document", { document_id: "pair", start_line: 1, end_line: 2 }, { maxResultCharacters: 500 });
  await run("read, a document that says it has no lines", "read_document", { document_id: "hollow", start_line: 1 });
  await run("read past the end", "read_document", { ...onLog, start_line: 999 });
  await run("search, keywords", "search_document", { ...onLog, query: "payment failed", max_results: 1 });
  await run("search, keywords, under a limit of 500: the one passage does not fit", "search_document", { ...onLog, query: "payment failed", max_results: 1 }, { maxResultCharacters: 500 });
  await run("search, 50 matches under a limit of 500", "search_document", { ...onLog, query: "INFO", mode: "exact", max_results: 50 }, { maxResultCharacters: 500 });
  await run("search, one match with its lines around it under a limit of 500", "search_document", { ...onLog, query: "order 1029", mode: "exact" }, { maxResultCharacters: 500 });
  await run("search, grouped counts under a limit of 500", "search_document", { ...onLog, query: "took (\\d+)ms", mode: "regex", group_by: "capture" }, { maxResultCharacters: 500 });
  await run("search, counts by minute, one group asked for: the largest, not the first", "search_document", { ...onLog, query: "2026-03", mode: "exact", group_by: "minute", max_results: 1 });
  await run("search, counts by minute: in the order of the file, not of the counts", "search_document", { ...onLog, query: "2026-03", mode: "exact", group_by: "minute", from_line: 100 });
  await run("search, matching lines that have no group", "search_document", { ...onLog, query: "ERROR|took (\\d+)ms", mode: "regex", group_by: "capture", max_results: 2 });
  await run("search, more than 10,000 groups: the rest is counted together", "search_document", { document_id: "keys", query: "key (\\d+)", mode: "regex", group_by: "capture", max_results: 2 });
  {
    // A scan looks at the clock every 256 lines and stops after 3 seconds: here the clock jumps.
    let clock = 0;
    const now = vi.spyOn(performance, "now").mockImplementation(() => (clock += 5_000));
    await run("search, the scan runs out of time at line 256 of 261", "search_document", { document_id: "csv", query: "gadget", mode: "exact", max_results: 1 });
    await run("search with counts, the scan runs out of time", "search_document", { document_id: "csv", query: "gadget", mode: "exact", group_by: "shape", max_results: 1 });
    now.mockRestore();
  }
  await run("search, a regex that does not compile", "search_document", { ...onLog, query: "(", mode: "regex" });
  for (const limit of [3_200, 1_500, 900, 500]) await run(`overview of headings under a limit of ${limit}`, "get_document_overview", { document_id: "md" }, { maxResultCharacters: limit });
  await run("overview of a log under a limit of 500", "get_document_overview", onLog, { maxResultCharacters: 500 });
  await run("overview of a table under a limit of 500", "get_document_overview", { document_id: "csv" }, { maxResultCharacters: 500 });
  await run("aggregate under a limit of 500", "aggregate_table", { document_id: "csv", metrics: ["count"], group_by: ["region", "product"] }, { maxResultCharacters: 500 });
  await run("aggregate, 2 groups asked for of 4: no note says so", "aggregate_table", { document_id: "csv", group_by: "region", limit: 2 });
  await run("aggregate, more than 10,000 groups: the rows of the rest are counted together", "aggregate_table", { document_id: "keys", group_by: "name", limit: 1 });
  await run("aggregate, a sum over a column of words", "aggregate_table", { document_id: "csv", metrics: ["sum:region"] });
  await run("aggregate, a filter without a column", "aggregate_table", { document_id: "csv", filters: [{ op: "=" }] });

  const whole = { document_id: "short", task: "Summarize the errors" };
  const items = { ...whole, output: "items" };
  s.note("analyze: the answer is cut to fit 12,000 characters, not the 500 asked for", "analyze_whole_document", whole, { maxResultCharacters: 500 });
  const answer = await tools.execute("analyze_whole_document", whole, { maxResultCharacters: 500 });
  const text = String(answer.answer);
  expect(text).toBe(`${"A".repeat(text.length - 1)}…`);
  s.note("  ->", { ...answer, answer: new Mark(`<${text.length - 1} times A and an ellipsis>`) }, new Mark(`as JSON: ${JSON.stringify(answer).length} characters`));
  await run("analyze, items; one label given as text", "analyze_whole_document", { ...items, labels: " warn " });
  await run("analyze, a filter that is text is not used", "analyze_whole_document", { ...items, lines_matching: "WARN" });
  await run("analyze, a filter with a blank query is not used", "analyze_whole_document", { ...items, lines_matching: { query: " " } });
  await run("analyze, a filter by keywords: the lines of the passages", "analyze_whole_document", { ...items, lines_matching: { query: "payment failed", mode: "keywords", context_lines: 0 } });
  await run("analyze, a filter with lines around given as text: 2 lines around", "analyze_whole_document", { ...items, lines_matching: { query: "ERROR", context_lines: "9" } });
  await run("analyze, a filter with 99 lines around: 15", "analyze_whole_document", { ...items, lines_matching: { query: "ERROR", context_lines: 99 } });
  await run("analyze, a filter with 1.5 lines around: 1", "analyze_whole_document", { ...items, lines_matching: { query: "ERROR", context_lines: 1.5 } });
  await run("analyze, a filter with an unknown mode: exact", "analyze_whole_document", { ...items, lines_matching: { query: "payment failed", mode: "fuzzy" } });
  await run("analyze, a filter that matches nothing", "analyze_whole_document", { ...whole, lines_matching: { query: "no such text" } });
  await run("analyze, items, a filter that matches nothing", "analyze_whole_document", { ...items, lines_matching: { query: "no such text" } });
  await run("analyze, more parts than requests left", "analyze_whole_document", whole, { maxRequests: 2 });
  await run("analyze, requests left for the parts but not for the answer", "analyze_whole_document", whole, { maxRequests: 3 });
  await run("analyze, a label of 41 characters", "analyze_whole_document", { ...whole, labels: ["l".repeat(41)] });
  await run("analyze, labels that are no strings", "analyze_whole_document", { ...whole, labels: [{ bad: true }] });
  await run("analyze, no task", "analyze_whole_document", { document_id: "short" });
  await run("analyze, an unknown document", "analyze_whole_document", { document_id: "nope", task: "x" });
  s.note(`usage reports from generateText: ${usage.length}, each`, usage[0]);

  await run("an extra tool", "echo", { text: "hello" });
  await run("an unknown tool", "nope", {});
  await run("document_id with spaces around it", "read_document", { document_id: " log ", start_line: 1, end_line: 1 });
  await run("a document that is not attached", "read_document", { document_id: "notes", start_line: 1 });

  s.title("maxWholeDocumentReads");
  const nothing = { ...whole, lines_matching: { query: "no such text" } };
  for (const most of [undefined, 0, -1, 1.9, Number.NaN]) {
    const limited = createDocumentTools({ store, documentIds: ["short"], budget, generate, maxWholeDocumentReads: most });
    const outs = [];
    for (let tries = 0; tries < 4; tries++) outs.push(await limited.execute("analyze_whole_document", nothing));
    s.note(`${most}: ${outs.filter((out) => out.error === undefined).length} of 4 whole reads run; the last gives`, outs[3]);
  }

  s.title("names and the list of valid documents");
  const many = createDocumentTools({ store, documentIds: list(17, (at) => `doc${at + 1}`), names: { doc1: "one.txt", doc16: "sixteen.txt" }, budget });
  s.row("a name given at the start is used at once", describeWith(many), "read_document", { document_id: "doc1" });
  await runOn(many)("17 documents and an unknown one asked for: the first 15 are listed", "read_document", { document_id: "nope" });

  s.title("extra tools");
  const context: unknown[] = [];
  const extras = createDocumentTools({
    store,
    documentIds: ["log"],
    budget: resolveBudget({ toolResultCharacters: 600 }),
    extraTools: [
      tool("thrower", () => {
        throw new Error("tool exploded");
      }),
      tool("text_thrower", () => {
        throw "only text";
      }),
      tool("too_much", () => ({ answer: "long answer ".repeat(100) })),
      // 611 characters as JSON while each half pair is written as six; 111 once they are replaced.
      tool("half_pairs", () => ({ text: "\ud83d".repeat(100) })),
      tool("nothing", () => undefined),
      tool("read_document", (args, given) => {
        context.push(given);
        return { output: "from the extra tool", args };
      }),
      tool("twin", () => ({ output: "first" }), () => "First twin"),
      tool("twin", () => ({ output: "second" })),
    ],
  });
  const extra = async (label: string, name: string, args: Record<string, unknown>, signal?: AbortSignal) => {
    s.note(label, name, args);
    s.note("  ->", await extras.execute(name, args, {}, signal));
  };
  s.note(`declared: ${extras.declarations.map((declaration) => declaration.name).join(" ")}`);
  await extra("throws an Error", "thrower", {});
  await extra("throws text", "text_thrower", {});
  await extra("returns too much", "too_much", {});
  await extra("returns half pairs: the result is cut first and they are replaced after", "half_pairs", {});
  await extra("returns undefined", "nothing", {});
  const signal = new AbortController().signal;
  await extra("named like a file tool: it runs in place of the file tool", "read_document", { ...onLog, start_line: 1 }, signal);
  expect(context).toEqual([{ signal }]);
  expect((context[0] as { signal: AbortSignal }).signal).toBe(signal);
  await extra("two with one name: the last one runs", "twin", {});
  s.row("two with one name: the last one has no describe", describeWith(extras), "twin", {});
  s.row("named like a file tool, without a describe: the file tool's words", describeWith(extras), "read_document", { ...onLog, start_line: 1 });
  await extra("analyze without a generate", "analyze_whole_document", { ...onLog, task: "x" });

  s.title("a store whose documents carry no line starts");
  class BareStore extends MemoryDocumentStore {
    override async get(id: string) {
      const document = await super.get(id);
      return document && { meta: document.meta, text: document.text };
    }
  }
  const bare = new BareStore();
  await bare.put(await fixture("log"));
  const runBare = runOn(createDocumentTools({ store: bare, documentIds: ["log"], budget }));
  await runBare("overview of a log under a limit of 500: as with line starts", "get_document_overview", onLog, { maxResultCharacters: 500 });
  await runBare("search, one match with its lines around it: as with line starts", "search_document", { ...onLog, query: "order 1029", mode: "exact" }, { maxResultCharacters: 500 });
  await s.end();
});
