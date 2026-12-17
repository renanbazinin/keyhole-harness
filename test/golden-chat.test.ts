// Golden record of askWithHarness: chats without tool rounds, files sent whole, the system text,
// and the bypassHarness path. See test/helpers/record.ts for what is recorded.
import { test } from "vitest";
import { auth, call, fixture, server, storeWith, tool, user } from "./helpers/fixtures.js";
import { fakeDate, group, note } from "./helpers/record.js";

fakeDate();

test("01 plain chat", async () => {
  const g = group("01-chat-plain");
  const chat = { store: await storeWith(), documentIds: [], messages: user("Hello there") };
  await g.ask("reply not streamed", [{ text: "Hi." }], chat);
  await g.ask("the same with onEvent only", [{ text: "Hi." }], chat, { listeners: "events" });
  await g.ask("the same with no listener", [{ text: "Hi." }], chat, { listeners: "none" });
  await g.end();
});

test("02 streaming, thinking, usage", async () => {
  const g = group("02-chat-stream-usage");
  const chat = { store: await storeWith(), documentIds: [], messages: user("Hello there") };
  await g.ask(
    "streamed thinking and text, usage, a model token scale",
    [
      {
        streamThinking: ["Let me ", "", "think."],
        streamText: ["Hel", "", "lo."],
        usage: { inputTokens: 80, cachedInputTokens: 10, outputTokens: 5, thoughtTokens: 3 },
        providerUsage: { extra: { speed: 1 } },
        finishReason: "stop",
        finish: "complete",
      },
    ],
    chat,
    { model: { capabilities: { contextTokens: 8_192, tokenScale: 1.2 } } },
  );
  await g.ask(
    "thinking in the reply, usage without input tokens, token scale 0",
    [{ text: "Hi.", thinking: "I thought.", usage: { outputTokens: 2 } }],
    chat,
    { model: { capabilities: { contextTokens: 8_192, tokenScale: 0 } } },
  );
  await g.ask(
    "thinking streamed and in the reply: the reply's is ignored",
    [{ streamThinking: ["A"], text: "Hi.", thinking: "B", usage: { inputTokens: 0 } }],
    chat,
  );
  await g.ask(
    "text streamed and in the reply: no second delta",
    [{ streamText: ["Hi", "."], text: "Hi. And more.", usage: { inputTokens: 9_999 } }],
    chat,
  );
  await g.ask("streamed with onEvent only", [{ streamThinking: ["T"], streamText: ["Hi."] }], chat, {
    listeners: "events",
  });
  await g.end();
});

test("03 final turn without text", async () => {
  const g = group("03-final-no-text");
  const chat = { store: await storeWith(), documentIds: [], messages: user("Hello there") };
  await g.ask("empty, then text that is not streamed", [{ text: "" }, { text: "Answer." }], chat);
  await g.ask("empty twice", [{ text: "  " }, { text: "" }], chat);
  await g.ask("empty with thinking, then streamed", [{ text: "", thinking: "hm" }, { streamText: ["Ans", "wer."] }], chat);
  await g.end();
});

test("04 files sent whole", async () => {
  const g = group("04-inline");
  await g.ask(
    "a text file",
    [{ text: "The launch is on Friday (notes.txt L2). Budget in line 3. Also (notes.txt L40)." }],
    { store: await storeWith("notes"), documentIds: ["notes"], messages: user("When is the launch?") },
  );
  await g.ask(
    "a csv file: aggregate_table is offered",
    [
      { text: "", calls: [call("aggregate_table", { document_id: "sales", metrics: ["sum:amount"], group_by: ["region"] }, "a1")] },
      { text: "North total is 15 (sales.csv L2), see row 3." },
    ],
    { store: await storeWith("sales"), documentIds: ["sales"], messages: user("Total per region?"), skills: false },
  );
  await g.ask(
    "a small Markdown file with a table: aggregate_table is offered, and its block shows its document_id",
    [
      { text: "", calls: [call("aggregate_table", { document_id: "memo", metrics: ["sum:tickets"], group_by: ["team"] }, "m1")] },
      { text: "Alpha has 15 tickets (memo.md L5)." },
    ],
    { store: await storeWith("memo"), documentIds: ["memo"], messages: user("Tickets per team?"), skills: false },
  );
  await g.ask(
    "an empty file and a text file",
    [{ text: "Nothing there (empty.txt L1), but see (notes.txt L4)." }],
    { store: await storeWith("empty", "notes"), documentIds: ["notes", "empty"], messages: user("What is in the files?") },
  );
  await g.ask(
    "a window of 120 tokens: the file still goes in whole, the plan does not count the system text",
    [{ text: "On Friday (notes.txt L2)." }],
    { store: await storeWith("notes"), documentIds: ["notes"], messages: user("When is the launch?"), budget: { contextTokens: 120 } },
  );
  {
    // A file taken in by the package has at least one line, so this description is made by hand.
    const empty = await fixture("empty");
    const store = await storeWith();
    await store.put({ ...empty, meta: { ...empty.meta, id: "hollow", name: "hollow.txt", lines: 0 } });
    await g.ask("a document whose description says 0 lines", [{ text: "Nothing in it (hollow.txt L1)." }], {
      store,
      documentIds: ["hollow"],
      messages: user("What is in the file?"),
    });
  }
  await g.end();
});

test("21 system text and order of the files", async () => {
  const g = group("21-system-and-order");
  const none = await storeWith();
  await g.ask(
    "Hebrew question, own system text, files whole and as cards, a repeated and an unknown id",
    [{ text: "תשובה." }],
    {
      store: await storeWith("log", "notes", "sales", "md"),
      documentIds: ["md", "log", "notes", "sales", "notes", "missing"],
      messages: user("מה כתוב בקבצים?"),
      system: "  Persona text.  ",
      skills: false,
    },
  );
  await g.ask("Chinese question, blank system text", [{ text: "你好" }], {
    store: none,
    documentIds: [],
    messages: user("你好吗"),
    system: "   ",
  });
  const questions = {
    blank: "   ",
    accented: "¿Qué tal está?",
    Arabic: "مرحبا",
    Persian: "چطوری",
    Russian: "Привет",
    Ukrainian: "Привіт",
  };
  for (const [label, question] of Object.entries(questions)) {
    await g.ask(`question: ${label}`, [{ text: "ok" }], { store: none, documentIds: [], messages: user(question) });
  }
  await g.ask("small inline budget: the second small file becomes a card", [{ text: "ok" }], {
    store: await storeWith("notes", "sales"),
    documentIds: ["notes", "sales"],
    messages: user("Hi"),
    budget: { inlineTokens: 30 },
    skills: false,
  });
  await g.ask(
    "the model's limits lower a given budget",
    [{ text: "ok" }],
    {
      store: await storeWith("notes"),
      documentIds: ["notes"],
      messages: user("Hi"),
      budget: { contextTokens: 6_000, inlineTokens: 9_000, reservedTokens: 3_000, mapChunkTokens: 5_000, toolResultCharacters: 9_000 },
    },
    { model: { capabilities: { contextTokens: 4_096.9, maxRequestBytes: 500_000 } } },
  );
  await g.ask(
    "the question is in the last of several user messages; the files go into the first",
    [{ text: "ok" }],
    {
      store: await storeWith("notes", "log"),
      documentIds: ["notes", "log"],
      messages: [
        { role: "user", text: "First question" },
        { role: "assistant", text: "First answer" },
        { role: "user", parts: [{ text: "שאלה" }, { text: "second part" }] },
      ],
    },
  );
  await g.end();
});

test("16 bypassHarness", async () => {
  const g = group("16-bypass");
  const none = await storeWith();
  await g.ask("no file, reply not streamed: no text_delta", [{ text: "Raw hi." }], {
    store: none,
    documentIds: [],
    messages: user("Hello"),
    bypassHarness: true,
  });
  await g.ask(
    "a whole, a cut and a dropped file; streamed with empty pieces; usage; Hebrew; own system text",
    [
      {
        streamThinking: ["thinking", ""],
        streamText: ["Friday (notes.txt L2). ", "", "Also (app.log L5) and (app.log L150)."],
        usage: { inputTokens: 5_000, outputTokens: 20 },
        finishReason: "stop",
      },
    ],
    {
      store: await storeWith("notes", "log", "md"),
      documentIds: ["notes", "log", "md"],
      messages: [
        { role: "user", text: "Earlier" },
        { role: "assistant", text: "Earlier answer" },
        { role: "user", text: "מתי ההשקה?" },
      ],
      system: "  You are terse.  ",
      budget: { contextTokens: 4_096 },
      bypassHarness: true,
    },
  );
  await g.ask(
    "thinking in the reply, a model token scale, usage",
    [{ text: "X", thinking: "T", usage: { inputTokens: 300, thoughtTokens: 4 } }],
    { store: await storeWith("notes"), documentIds: ["notes"], messages: user("Hello"), bypassHarness: true },
    { model: { capabilities: { contextTokens: 8_192, tokenScale: 1.5 } } },
  );
  await g.ask("empty reply, empty file", [{ text: "" }], {
    store: await storeWith("empty"),
    documentIds: ["empty"],
    messages: user("Hello"),
    bypassHarness: true,
  });
  await g.ask("401: an error event without a partial, and a throw", [{ throw: auth() }], {
    store: await storeWith("notes"),
    documentIds: ["notes"],
    messages: user("Hello"),
    bypassHarness: true,
  });
  await g.ask("a plain Error: no kind", [{ throw: new Error("boom") }], {
    store: none,
    documentIds: [],
    messages: user("Hello"),
    bypassHarness: true,
  });
  await g.ask("503 after a streamed piece, then success", [{ streamText: ["par"], throw: server() }, { streamText: ["Fine."] }], {
    store: none,
    documentIds: [],
    messages: user("Hello"),
    bypassHarness: true,
  });
  await g.ask(
    "a reply that holds a tool call, with extra tools, tool rounds in the history and loop options given",
    [{ text: "Text before.", calls: [call("echo", { text: "x" }, "b1")], finishReason: "tool_calls" }],
    {
      store: await storeWith("sales"),
      documentIds: ["sales"],
      messages: [
        { role: "user", text: "Earlier question" },
        {
          role: "tools",
          calls: [{ id: "h1", name: "read_document", args: { document_id: "sales" }, result: { content: "x".repeat(600) } }],
        },
        { role: "model", text: "Earlier answer." },
        { role: "user", text: "Now?" },
      ],
      extraTools: [tool("echo", () => ({ output: "never run" }))],
      maxTurns: 3,
      keepFullRounds: 0,
      wholeDocumentAnalysis: true,
      bypassHarness: true,
    },
    { model: { generateText: () => "never asked" } },
  );
  {
    const controller = new AbortController();
    await g.ask(
      "aborted while the model answers",
      [
        (_request, hooks) => {
          note(`hooks.signal is the signal given: ${hooks?.signal === controller.signal}`);
          controller.abort(new Error("stopped by the test"));
          return { streamText: ["par"], throw: controller.signal.reason };
        },
      ],
      { store: none, documentIds: [], messages: user("Hello"), bypassHarness: true, signal: controller.signal },
    );
  }
  await g.ask("the last message is not from the user: a plan event, then a throw", [{ text: "never" }], {
    store: none,
    documentIds: [],
    messages: [{ role: "user", text: "Q" }, { role: "assistant", text: "A" }],
    bypassHarness: true,
  });
  await g.end();
});
