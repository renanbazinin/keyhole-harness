// Golden record of askWithHarness: tool rounds. The document tools, repeated calls, failures and
// their hints, too many calls, extra tools, tools that run undeclared, and tools with one name.
import { expect, test } from "vitest";
import { BUILTIN_DECLARATIONS, type ToolDeclaration } from "../src/index.js";
import { call, read, storeWith, tool, user } from "./helpers/fixtures.js";
import { fakeDate, group, note } from "./helpers/record.js";

fakeDate();

const search = (args: Record<string, unknown>, id: string) => call("search_document", { document_id: "log", ...args }, id);
const overview = (document: string, id: string) => call("get_document_overview", { document_id: document }, id);

test("05 a card and the document tools", async () => {
  const g = group("05-card-tools");
  await g.ask(
    "search, overview and two reads, then an answer with citations",
    [
      {
        text: "",
        calls: [
          search({ query: "payment failed", mode: "exact", max_results: 3, context_lines: 1 }, "c1"),
          overview("log", "c2"),
          read(85, 95, "c3"),
          read(-5, undefined, "c4"),
        ],
      },
      { text: "Payments failed (app.log L29) and (app.log L116). See lines 156-160 of app.log." },
    ],
    { store: await storeWith("log"), documentIds: ["log"], messages: user("Which payments failed?") },
  );

  // The declarations sent are the exported objects and the caller's own, in one array for all requests.
  const echo = tool("echo", (args) => ({ output: `echo:${String(args.text)}` }));
  const sent: Array<ToolDeclaration[] | undefined> = [];
  await g.ask(
    "which declaration objects are sent",
    [
      (request) => {
        sent.push(request.tools);
        return { text: "", calls: [read(1, 2, "i1")] };
      },
      (request) => {
        sent.push(request.tools);
        return { text: "Done." };
      },
    ],
    { store: await storeWith("log", "sales"), documentIds: ["log", "sales"], messages: user("Look"), extraTools: [echo], skills: false },
  );
  expect(sent[1]).toBe(sent[0]);
  expect(sent[0]).toHaveLength(5);
  expect(sent[0]?.[0]).toBe(BUILTIN_DECLARATIONS.search);
  expect(sent[0]?.[1]).toBe(BUILTIN_DECLARATIONS.read);
  expect(sent[0]?.[2]).toBe(BUILTIN_DECLARATIONS.overview);
  expect(sent[0]?.[3]).toBe(BUILTIN_DECLARATIONS.aggregate);
  expect(sent[0]?.[4]).toBe(echo.declaration);
  await g.end();
});

test("06 search variants and failure hints", async () => {
  const g = group("06-search-variants");
  await g.ask(
    "keywords, grouped counts, failures in a row",
    [
      {
        text: "",
        calls: [
          search({ query: "slow query shard" }, "s1"),
          search({ query: "payment failed", mode: "regex", group_by: "hour" }, "s2"),
          search({ query: "x".repeat(301), mode: "regex" }, "s3"),
          search({ query: "(a+)+b", mode: "regex" }, "s4"),
          read(1, 2, "s5", "nope"),
          search({ query: "" }, "s6"),
          search({ query: "", mode: "exact" }, "s7"),
          search({ query: " ", mode: "exact" }, "s8"),
        ],
      },
      {
        text: "",
        calls: [
          search({ query: "ERROR", mode: "exact", from_line: 9999 }, "s9"),
          read(9999, undefined, "s10"),
          search({ query: "ERROR", mode: "exact", group_by: "weekday" }, "s11"),
          search({ query: "ERROR", mode: "exact", group_by: "weekday" }, "s12"),
          search({ query: "order (\\d+)", mode: "regex", group_by: "capture", max_results: 3 }, "s13"),
          search({ query: "WARN", mode: "exact", order: "last", max_results: 2, case_sensitive: "true", whole_word: 1 }, "s14"),
          search({ query: "payment", mode: "exact", group_by: "capture" }, "s15"),
          search({ query: "took", mode: "exact", group_by: "shape", from_line: "10", to_line: "120" }, "s16"),
        ],
      },
      { text: "Five payments failed (app.log L29)." },
    ],
    { store: await storeWith("log"), documentIds: ["log"], messages: user("Count failures") },
  );
  await g.end();
});

test("07 repeated calls get pointers", async () => {
  const g = group("07-dedup");
  const errors = (id: string, query = "ERROR", most = 2) => search({ query, mode: "exact", max_results: most }, id);
  const regions = (id: string) => call("aggregate_table", { document_id: "csv", metrics: ["count"], group_by: ["region"] }, id);
  await g.ask(
    "pointers, and the calls that get none",
    [
      { text: "", calls: [read(1, 40, "r1"), overview("log", "o1"), errors("s1"), regions("a1")] },
      {
        text: "",
        calls: [
          read(5, 10, "r2"),
          overview("log", "o2"),
          errors("s2"),
          regions("a2"),
          read(30, 60, "r3"),
          read(30, 60, "r4"),
          read(150, 9999, "r5"),
          read(155, 160, "r6"),
        ],
      },
      { text: "", calls: [errors("s3", "INFO", 50), read(1, 2, "e1", "nope")] },
      {
        text: "",
        calls: [
          errors("s4", "INFO", 50),
          read(1, 2, "e2", "nope"),
          overview("csv", "o3"),
          read(5, 10, "r7", "csv"),
          read(-3, undefined, "r8"),
          read(500, 510, "r9"),
          read(2, 3, "r10"),
        ],
      },
      { text: "Done (app.log L5)." },
    ],
    { store: await storeWith("log", "csv"), documentIds: ["log", "csv"], messages: user("Look around"), skills: false },
  );
  await g.end();
});

test("08 more calls than one turn allows", async () => {
  const g = group("08-too-many-calls");
  await g.ask(
    "three calls, limit 1.9",
    [{ text: "", calls: [read(1, 2, "x1"), read(3, 4, "x2"), read(5, 6, "x3")] }, { text: "Read (app.log L1)." }],
    { store: await storeWith("log"), documentIds: ["log"], messages: user("Read"), limits: { callsPerTurn: 1.9 } },
  );
  await g.ask(
    "calls without ids over two turns: the ids repeat",
    [{ text: "", calls: [read(1, 2), read(3, 4)] }, { text: "", calls: [read(5, 6)] }, { text: "Read (app.log L1)." }],
    { store: await storeWith("log"), documentIds: ["log"], messages: user("Read") },
  );
  await g.end();
});

test("22 table errors and odd arguments", async () => {
  const g = group("22-table-and-edge-calls");
  const table = (args: Record<string, unknown>, id: string) => call("aggregate_table", { document_id: "csv", ...args }, id);
  const north = { metrics: ["count"], filters: [{ column: "region", op: "=", value: "north" }], order_by: "key", limit: 2, header_rows: 1, table: 1 };
  await g.ask(
    "aggregate errors, filters and a repeat; a tail read with an end; a search with one match",
    [
      {
        text: "",
        calls: [
          table({ metrics: ["sum:nosuch"] }, "a1"),
          table(north, "a2"),
          table(north, "a3"),
          table({ metrics: ["count"], filters: [{ column: "region", op: "bogus" }] }, "a4"),
          table({ metrics: ["count"], filters: { column: "amount", op: ">", value: 100 } }, "a5"),
          table({ metrics: [{ bad: true }] }, "a6"),
          call("read_document", { document_id: "log", start_line: -3, end_line: 159 }, "r1"),
          search({ query: "order 1087", mode: "exact", to_line: 100 }, "s1"),
        ],
      },
      {
        text: "",
        calls: [
          table({ metrics: ["count"], filters: [{ column: "region", op: "bogus" }] }, "a7"),
          call("read_document", { document_id: "log", start_line: "5", end_line: "6" }, "r2"),
          call("read_document", { document_id: " log " }, "r3"),
          call("read_document", {}, "r4"),
          call("search_document", { document_id: "log" }, "s2"),
          overview("csv", "o1"),
        ],
      },
      { text: "Done (orders.csv row 2)." },
    ],
    { store: await storeWith("log", "csv"), documentIds: ["log", "csv"], messages: user("Totals?"), skills: false },
  );
  await g.end();
});

test("19 extra tools only", async () => {
  const g = group("19-extra-tools-only");
  const list = <T>(length: number, item: (at: number) => T) => Array.from({ length }, (_, at) => item(at));
  const tools = [
    tool("echo", (args) => ({ output: `echo:${String(args.text)}` }), (args) => `Echo\n\t${String(args.text)}`),
    tool("big_answer", () => ({ answer: "long answer ".repeat(100), source: "toy" })),
    tool("big_list", () => ({ items: list(60, (i) => ({ i, text: `item number ${i}` })), note: "All items." })),
    tool("plain", () => ({ value: 1 })),
    tool("big_blob", () => ({ blob: "y".repeat(1_500) })),
    tool("doc_tool", (args) => ({ document: "virtual.txt", seen: args.document_id })),
    tool("bad_unicode", () => ({ text: "lone \ud83d surrogate" })),
    tool("m_tool", () => ({
      total_matching_lines: 3,
      note: "Toy matches.",
      matches: [1, 2, 3].map((n) => ({
        line: n * 10,
        text: "match text ".repeat(4),
        before: list(4, (i) => `before ${n}.${i} ${"b".repeat(30)}`),
        after: list(4, (i) => `after ${n}.${i} ${"a".repeat(30)}`),
      })),
    })),
    tool("m_many", () => ({ matches: list(30, (i) => ({ line: i + 1, text: `match number ${i} ${"m".repeat(30)}` })) })),
    tool("p_tool", () => ({ passages: list(20, (i) => ({ from: i * 10 + 1, to: i * 10 + 5, text: `passage ${i} ${"p".repeat(40)}` })) })),
    tool("g_tool", () => ({ groups: list(60, (i) => ({ key: `group ${i}`, count: i, lines: [i + 1] })) })),
  ];
  const chat = { store: await storeWith(), documentIds: [], extraTools: tools, budget: { toolResultCharacters: 900 } };
  await g.ask(
    "every toy tool, an unknown tool, and the same calls again",
    [
      {
        text: "",
        calls: [
          call("echo", { text: "hello" }, "x1"),
          call("big_answer", {}, "x2"),
          call("big_list", {}, "x3"),
          call("plain", {}, "x4"),
          call("big_blob", {}, "x5"),
          call("doc_tool", { document_id: "virtual" }, "x6"),
          call("nope", {}, "x7"),
          call("bad_unicode", {}, "x8"),
        ],
      },
      {
        text: "",
        calls: [
          call("echo", { text: "hello" }, "x9"),
          call("doc_tool", { document_id: "virtual" }, "x10"),
          call("m_tool", {}, "x11"),
          call("m_many", {}, "x12"),
          call("p_tool", {}, "x13"),
          call("g_tool", {}, "x14"),
        ],
      },
      { text: "The echo said hello (virtual.txt L3)." },
    ],
    { ...chat, messages: user("Use the tools") },
  );
  await g.ask("a streamed answer on the first turn", [{ streamText: ["No tools ", "needed."] }], { ...chat, messages: user("Hi") });
  await g.ask("an answer on the first turn that is not streamed", [{ text: "No tools needed." }], { ...chat, messages: user("Hi") });
  await g.end();
});

test("24 tools that run undeclared, tools with one name, and results of extra tools", async () => {
  const g = group("24-undeclared-and-clashes");
  await g.ask(
    "a small csv only: aggregate_table alone is declared, the other document tools run all the same",
    [
      {
        text: "",
        calls: [
          read(1, 3, "u1", "sales"),
          call("search_document", { document_id: "sales", query: "north", mode: "exact" }, "u2"),
          overview("sales", "u3"),
          call("analyze_whole_document", { document_id: "sales", task: "Sum it up" }, "u4"),
        ],
      },
      { text: "North appears twice (sales.csv L2)." },
    ],
    { store: await storeWith("sales"), documentIds: ["sales"], messages: user("What is in the table?"), skills: false },
  );
  await g.ask(
    "no file and one extra tool: the document tools answer that no files are attached",
    [
      {
        text: "",
        calls: [
          call("search_document", { document_id: "ghost", query: "x" }, "n1"),
          read(1, 2, "n2", "ghost"),
          call("aggregate_table", { document_id: "ghost" }, "n3"),
        ],
      },
      { text: "There are no files." },
    ],
    { store: await storeWith(), documentIds: [], messages: user("Search"), extraTools: [tool("echo", () => ({ output: "unused" }))] },
  );
  await g.ask(
    "an extra tool named like a document tool wins; of two extra tools with one name the last one runs",
    [
      { text: "", calls: [read(1, 2, "k1"), call("twin", {}, "k2")] },
      { text: "", calls: [read(1, 2, "k3"), call("twin", {}, "k4")] },
      { text: "Done." },
    ],
    {
      store: await storeWith("log"),
      documentIds: ["log"],
      messages: user("Read"),
      extraTools: [
        tool("read_document", () => ({ output: "from the extra tool" }), () => "Extra read"),
        tool("twin", () => ({ output: "first" }), () => "First twin"),
        tool("twin", () => ({ output: "second" })),
      ],
    },
  );
  await g.ask(
    "a failing extra tool between two failing regex searches: no hint, then one",
    [
      {
        text: "",
        calls: [
          search({ query: "(a+)+b", mode: "regex" }, "f1"),
          call("refuser", {}, "f2"),
          search({ query: "(a+)+b", mode: "regex" }, "f3"),
          search({ query: "(b+)+c", mode: "regex" }, "f4"),
          call("refuser", {}, "f5"),
          call("refuser", {}, "f6"),
        ],
      },
      { text: "Done." },
    ],
    {
      store: await storeWith("log"),
      documentIds: ["log"],
      messages: user("Search"),
      extraTools: [tool("refuser", () => ({ error: "the tool said no" }))],
    },
  );
  await g.ask(
    "results of extra tools: a long failing one loses its error key, a long thrown message is kept, an error that is no string",
    [
      { text: "", calls: [call("long_failure", {}, "j1"), call("long_throw", {}, "j2"), call("odd_error", {}, "j3"), call("list_result", {}, "j4")] },
      { text: "Done." },
    ],
    {
      store: await storeWith(),
      documentIds: [],
      messages: user("Run"),
      budget: { toolResultCharacters: 600 },
      extraTools: [
        tool("long_failure", () => ({ ok: false, error: "it failed", logs: Array.from({ length: 80 }, (_, at) => `log line ${at}`) })),
        tool("long_throw", () => {
          throw new Error(`thrown: ${"z".repeat(700)}`);
        }),
        tool("odd_error", () => ({ error: 404 })),
        tool("list_result", () => ["a", "list"]),
      ],
    },
  );
  {
    const store = await storeWith("log");
    await g.ask(
      "the file is deleted from the store during the ask",
      [{ text: "", calls: [read(1, 2, "d1"), call("remover", {}, "d2"), read(3, 4, "d3"), read(1, 2, "d4")] }, { text: "Done." }],
      {
        store,
        documentIds: ["log"],
        messages: user("Read"),
        extraTools: [
          tool("remover", async () => {
            note(`the file was in the store: ${await store.delete("log")}`);
            return { output: "removed" };
          }),
        ],
      },
    );
  }
  await g.end();
});
