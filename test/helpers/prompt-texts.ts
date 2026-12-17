// Every text the harness sends to a model, for the prompt lint (test/prompt-lint.test.ts). A matrix
// of setups runs with fake models that record what they are sent: askWithHarness with each kind of
// file and each language rule, each note of the loop, whole-file reads through generateText, the web
// and sandbox tools, and what the WebLLM and OpenAI adapters add to a request on their own.
//
// Collected: system texts, every part of every message, tool declarations (names, descriptions,
// parameter names and descriptions, allowed values), the loop's notes, generateText's system and
// prompt, the forms of the skills (a request with purpose "form" is marked "(form)") and the skills'
// bodies. Not collected: tool results. The files and the scripted replies here are plain text, so a
// violation that the lint finds comes from the harness.
import { createOpenAiAdapter } from "../../src/adapters/openai.js";
import { createWebLlmAdapter, type WebLlmEngineLike } from "../../src/adapters/webllm.js";
import {
  askWithHarness,
  BUILTIN_DECLARATIONS,
  BUILTIN_SKILLS,
  ingestDocument,
  isTable,
  MemoryDocumentStore,
  type AskOptions,
  type AskResult,
  type JsonSchema,
  type ModelRequest,
  type StoredDocument,
  type ToolCall,
  type ToolDeclaration,
} from "../../src/index.js";
import { buildCustomExtraTools, createJsSandboxTool } from "../../src/sandbox/index.js";
import { scriptedModel, type ScriptedModelOptions, type ScriptedStep, type ScriptedText } from "../../src/testing/index.js";
import { web, type SearchProvider } from "../../src/web/index.js";
import { fixture } from "./fixtures.js";

/** One text sent to a model, and every place it was sent from. */
export type SentText = { text: string; where: string[] };

/** Texts by their content: a text sent from two places is one entry with two places. */
class Texts {
  private readonly places = new Map<string, string[]>();

  add(where: string, text: unknown): void {
    if (typeof text !== "string" || !text.trim()) return;
    const list = this.places.get(text);
    if (!list) this.places.set(text, [where]);
    else if (!list.includes(where)) list.push(where);
  }

  all(): SentText[] {
    return [...this.places].map(([text, where]) => ({ text, where }));
  }
}

function addSchema(texts: Texts, where: string, schema: JsonSchema): void {
  texts.add(`${where} › description`, schema.description);
  for (const value of schema.enum ?? []) texts.add(`${where} › allowed value`, value);
  for (const [name, inner] of Object.entries(schema.properties ?? {})) {
    texts.add(`${where} › parameter name`, name);
    addSchema(texts, `${where} › ${name}`, inner);
  }
  if (schema.items) addSchema(texts, `${where} › item`, schema.items);
}

function addDeclaration(texts: Texts, where: string, declaration: ToolDeclaration): void {
  texts.add(`${where} › name`, declaration.name);
  texts.add(`${where} › description`, declaration.description);
  addSchema(texts, where, declaration.parameters);
}

/** The system text, the parts of the messages and the tool declarations of one request of the loop. */
function addRequest(texts: Texts, where: string, request: ModelRequest): void {
  texts.add(`${where} › system`, request.system);
  request.messages.forEach((message, at) => {
    if (message.role === "tools") return;
    message.parts.forEach((part, index) => {
      const which = message.parts.length > 1 ? ` part ${index + 1}` : "";
      texts.add(`${where} › message ${at + 1} (${message.role})${which}`, part.text);
    });
  });
  for (const declaration of request.tools ?? []) addDeclaration(texts, `${where} › tool ${declaration.name}`, declaration);
}

/** The messages and native tools of a request body in the OpenAI format, as an adapter sends it. */
function addBody(texts: Texts, where: string, body: Record<string, unknown> | undefined): void {
  if (!body) throw new Error(`prompt matrix: "${where}" sent no request`);
  const messages = Array.isArray(body.messages) ? (body.messages as Array<{ role?: unknown; content?: unknown }>) : [];
  messages.forEach((message, at) => {
    if (message.role !== "tool") texts.add(`${where} › message ${at + 1} (${String(message.role)})`, message.content);
  });
  const tools = Array.isArray(body.tools) ? (body.tools as Array<{ function?: ToolDeclaration }>) : [];
  for (const tool of tools) {
    if (tool.function) addDeclaration(texts, `${where} › tool ${tool.function.name}`, tool.function);
  }
}

// --- The files ---

const LEVELS = ["INFO", "INFO", "INFO", "DEBUG", "INFO", "WARN", "INFO", "INFO", "INFO", "INFO", "INFO", "ERROR"];

/** A service log. Its errors and warnings hold an address, an id, a code, a quoted message and numbers. */
function serviceLog(count: number): string {
  const lines: string[] = [];
  for (let i = 1; i <= count; i++) {
    const stamp = `2026-03-01T10:${String(Math.floor(i / 60)).padStart(2, "0")}:${String(i % 60).padStart(2, "0")}Z`;
    const level = LEVELS[i % LEVELS.length]!;
    const message =
      level === "ERROR"
        ? `db pool exhausted host=10.0.4.${i % 8}:5432 request=3f2c1a9e-8b7d-4c6e-9f10-2a3b4c5d6e${String(i % 100).padStart(2, "0")} code=0x1f "too many clients" after ${3000 + i} ms`
        : level === "WARN"
          ? `slow query on shard ${i % 4} took ${200 + i} ms`
          : `request ${i} served path=/api/items/${i % 23} status=200`;
    lines.push(`${stamp} ${level} ${message}`);
  }
  return lines.join("\n");
}

async function storeOf(...documents: StoredDocument[]): Promise<MemoryDocumentStore> {
  const store = new MemoryDocumentStore();
  for (const document of documents) await store.put(document);
  return store;
}

/** One question for each language rule of src/core/language.ts. */
const QUESTIONS = {
  en: "What does the file say about errors?",
  he: "מה כתוב בקובץ על השגיאות?",
  ar: "ماذا يقول الملف عن الأخطاء؟",
  ru: "Что в файле сказано об ошибках?",
  // Accented Latin letters: the rule that names no language.
  fr: "Que dit le fichier sur les erreurs ? Réponds en détail.",
} as const;

const user = (text: string) => [{ role: "user" as const, text }];
const read = (document: string, from: number, to: number): ToolCall => ({
  name: "read_document",
  args: { document_id: document, start_line: from, end_line: to },
});
const analyze = (document: string, args: Record<string, unknown>): ToolCall => ({
  name: "analyze_whole_document",
  args: { document_id: document, task: "Summarize the errors", ...args },
});

/** Answers each whole-file prompt: items, or long notes on a part (so that they get merged), or a short merge or answer. */
function wholeFileWriter(request: { prompt: string }): ScriptedText {
  const lines = [...request.prompt.matchAll(/^(\d+)\| (.*)$/gm)].map(([, line, text]) => ({ line: Number(line), text: String(text) }));
  // Only a part holds numbered file lines: notes to merge, or to answer from, hold none.
  if (lines.length === 0) return { text: "The pool ran out of clients several times." };
  if (request.prompt.includes('"quote"')) {
    const items = lines.slice(0, 3).map(({ line, text }) => JSON.stringify({ line, label: "error", value: "x", quote: text.split(" ").slice(0, 5).join(" ") }));
    return { text: items.join("\n") };
  }
  return { text: `Errors from line ${lines[0]!.line} on. ${"The pool ran out of clients again. ".repeat(60)}` };
}

// --- The loop, through askWithHarness ---

const NOW = () => new Date(2026, 11, 15, 12, 0, 0);

const searchProvider: SearchProvider = {
  async search() {
    return [{ title: "A result", url: "https://example.org/a", snippet: "A snippet." }];
  },
};

const pageFetch = (async () =>
  new Response("<html><body><p>A short page.</p></body></html>", { headers: { "content-type": "text/html" } })) as typeof fetch;

/** Runs one question with a scripted model, and adds every request and generateText call it made. */
async function ask(
  texts: Texts,
  label: string,
  script: readonly ScriptedStep[],
  options: Omit<AskOptions, "model">,
  model: ScriptedModelOptions = {},
): Promise<{ requests: ModelRequest[]; result: AskResult }> {
  const scripted = scriptedModel(script, model);
  const result = await askWithHarness({ ...options, model: scripted.model });
  if (scripted.left() > 0) throw new Error(`prompt matrix: "${label}" left ${scripted.left()} scripted replies unused`);
  const where = `askWithHarness › ${label}`;
  scripted.requests.forEach((record, at) =>
    addRequest(texts, `${where} › request ${at + 1}${record.request.purpose === "form" ? " (form)" : ""}`, record.request),
  );
  scripted.generateCalls.forEach((record, at) => {
    texts.add(`${where} › generateText ${at + 1} › system`, record.request.system);
    texts.add(`${where} › generateText ${at + 1} › prompt`, record.request.prompt);
  });
  return { requests: scripted.requests.map((record) => record.request), result };
}

/** Adds the note that the loop put at the end of a request, and fails when it is not there. */
function addNote(texts: Texts, requests: readonly ModelRequest[], at: number, name: string): void {
  const last = requests[at]?.messages.at(-1);
  const text = last?.role === "user" && last.parts.length === 1 ? last.parts[0]!.text : undefined;
  if (!text || Object.values(QUESTIONS).some((question) => question === text)) {
    throw new Error(`prompt matrix: request ${at + 1} does not end with the ${name} note`);
  }
  texts.add(`loop note › ${name}`, text);
}

async function askMatrix(texts: Texts): Promise<void> {
  const answer: ScriptedStep[] = [{ text: "Answer." }];
  const log = await ingestDocument({ id: "log", name: "service.log", text: serviceLog(240) });
  const withLog = async (question: string = QUESTIONS.en) => ({ store: await storeOf(log), documentIds: ["log"], messages: user(question) });

  for (const [language, question] of Object.entries(QUESTIONS)) {
    await ask(texts, `no files (${language})`, answer, { store: new MemoryDocumentStore(), documentIds: [], messages: user(question) });
  }

  // How each file is sent, inline or as a card: checked, so that a change in planning cannot quietly
  // leave the matrix without one of them.
  const files: Array<[string, "inline" | "card", () => Promise<StoredDocument>]> = [
    ["small CSV, inline", "inline", () => fixture("sales")],
    ["large CSV, card", "card", () => fixture("csv")],
    ["large log with errors, card", "card", async () => log],
    ["Markdown file, card", "card", () => fixture("md")],
    ["plain text file, inline", "inline", () => fixture("notes")],
  ];
  for (const [label, placement, file] of files) {
    for (const language of ["en", "he"] as const) {
      const document = await file();
      // A table's skill asks its form first. With no operation picked, the question goes on as before.
      const script = isTable(document) ? [{ text: "operation: none" }, ...answer] : answer;
      const { result } = await ask(texts, `${label} (${language})`, script, {
        store: await storeOf(document),
        documentIds: [document.meta.id],
        messages: user(QUESTIONS[language]),
      });
      const sent = result.coverage[document.meta.id]?.placement;
      if (sent !== placement) throw new Error(`prompt matrix: "${label}" sent the file as ${sent ?? "nothing"}, not ${placement}`);
    }
  }
  // The table skill: its form filled in at once; asked again after refused answers; and a follow-up
  // about several tables, whose form quotes the earlier turn and asks which table.
  const orders = await fixture("csv");
  const total = "What is the total amount for the north region?";
  const filled = "operation: sum\ncolumn: amount\nfilters: north\ngroup: none";
  const withOrders = async () => ({ store: await storeOf(orders), documentIds: ["csv"], messages: user(total) });
  await ask(texts, "table skill: filled", [{ text: filled }, { text: "Answer." }], await withOrders());
  await ask(
    texts,
    "table skill: asked again",
    [{ text: "operation: total\ncolumn: amounts total\nfilters: nort\ngroup: product id" }, { text: filled }, { text: "Answer." }],
    await withOrders(),
  );
  // The other refusals: a column of the wrong type, a filter that is not one value, a second value
  // of a column, a filter too many, and a group written under another label.
  const refused = "operation: min\ncolumn: product\nfilters: region != north\nfilters: 2026-01-10\nfilters: 2026-02-11\nfilters: west\nsplit: product";
  await ask(texts, "table skill: other refusals", [{ text: refused }, { text: filled }, { text: "Answer." }], await withOrders());
  await ask(texts, "table skill: a follow-up about several tables", [{ text: "operation: none" }, { text: "Answer." }], {
    store: await storeOf(orders, await fixture("sales"), await fixture("memo")),
    documentIds: ["csv", "sales", "memo"],
    messages: [
      { role: "user", text: total },
      { role: "assistant", text: "The total amount for the north region is 8,000." },
      { role: "user", text: "And for the south region?" },
    ],
  });
  for (const skill of BUILTIN_SKILLS) texts.add(`skill ${skill.name} › body`, skill.body);

  // Raw mode cuts a file that does not fit the window, and says so in the text: a log too long for it.
  const longLog = await ingestDocument({ id: "log", name: "service.log", text: serviceLog(900) });
  const raw = await ask(texts, "large log, raw text (bypassHarness)", answer, {
    store: await storeOf(longLog),
    documentIds: ["log"],
    messages: user(QUESTIONS.en),
    bypassHarness: true,
  });
  const shown = raw.result.coverage.log?.readLines.at(-1)?.[1];
  if (shown === undefined || shown >= longLog.meta.lines) {
    throw new Error(`prompt matrix: raw mode did not cut the log (lines sent: ${shown ?? "none"} of ${longLog.meta.lines})`);
  }

  // Whole-file reads: notes on each part that get merged, items with and without labels, parts under a heading.
  const batch = await ingestDocument({ id: "batch", name: "batch.log", text: serviceLog(60) });
  const md = await fixture("md");
  const whole = { wholeDocumentAnalysis: true, budget: { inlineTokens: 1_000, mapChunkTokens: 700 }, limits: { wholeDocumentReads: 3 } };
  const writer = { generateText: wholeFileWriter };
  const withBatch = async () => ({ store: await storeOf(batch), documentIds: ["batch"], messages: user(QUESTIONS.en), ...whole });
  await ask(texts, "whole-file read: notes, merged", [{ text: "", calls: [analyze("batch", {})] }, { text: "Answer." }], await withBatch(), writer);
  await ask(
    texts,
    "whole-file read: items",
    [{ text: "", calls: [analyze("batch", { output: "items", labels: ["error", "warn"] }), analyze("batch", { output: "items" })] }, { text: "Answer." }],
    await withBatch(),
    writer,
  );
  await ask(
    texts,
    "whole-file read: Markdown under headings",
    [{ text: "", calls: [analyze("md", { task: "List the procedures" })] }, { text: "Answer." }],
    { store: await storeOf(md), documentIds: ["md"], messages: user(QUESTIONS.en), ...whole },
    writer,
  );

  // Each note of the loop, beside a log card.
  const final = await ask(texts, "final-answer note", [{ text: "", calls: [read("log", 1, 5)] }, { text: "Done." }], {
    ...(await withLog()),
    maxTurns: 2,
  });
  addNote(texts, final.requests, 1, "final answer");
  const empty = await ask(texts, "empty-reply note", [{ text: "" }, { text: "Done." }], await withLog());
  addNote(texts, empty.requests, 1, "empty reply");
  const malformed = await ask(
    texts,
    "malformed-call note",
    [{ text: "", calls: [{ name: "read_document", args: {}, problem: "bad json" }] }, { text: "Done." }],
    await withLog(),
  );
  addNote(texts, malformed.requests, 1, "malformed call");
  const noText = await ask(texts, "no-text note", [{ text: "" }, { text: "Done." }], { ...(await withLog()), maxTurns: 1 });
  addNote(texts, noText.requests, 1, "no answer text");

  // The web tools: the search decision asked through generateText, the system lines, the declarations.
  const searchFirst = { generateText: () => "NO" };
  await ask(
    texts,
    "web search and fetch",
    answer,
    {
      store: new MemoryDocumentStore(),
      documentIds: [],
      messages: user("What happened in Brennmoor today?"),
      plugins: [web({ searchProvider, fetchImpl: pageFetch, now: NOW })],
    },
    searchFirst,
  );
  await ask(texts, "web fetch only", answer, {
    store: new MemoryDocumentStore(),
    documentIds: [],
    messages: user("Read https://example.org/a"),
    plugins: [web({ fetchImpl: pageFetch, now: NOW })],
  });
  await ask(
    texts,
    "web tools beside a log card",
    answer,
    { ...(await withLog()), plugins: [web({ searchProvider, fetchImpl: pageFetch, now: NOW })] },
    searchFirst,
  );

  // The sandbox, and a custom tool whose author left its descriptions empty, with and without a file.
  const custom = buildCustomExtraTools([
    { id: "c1", name: "word_count", description: "", argName: "", argDescription: "", code: "return input.split(' ').length;", enabled: true },
  ]);
  await ask(texts, "sandbox and a custom tool, no files", answer, {
    store: new MemoryDocumentStore(),
    documentIds: [],
    messages: user("What is 17 * 23?"),
    extraTools: [createJsSandboxTool(), ...custom],
  });
  await ask(texts, "sandbox beside a log card", answer, { ...(await withLog()), extraTools: [createJsSandboxTool()] });
}

// --- The adapters ---

const SYSTEM = "You answer questions about service logs.";
const QUESTION = "How many errors are in service.log?";
const TOOLS = [BUILTIN_DECLARATIONS.search, BUILTIN_DECLARATIONS.read];
const CALL: ToolCall = { id: "c1", name: "read_document", args: { document_id: "log", start_line: 1, end_line: 2 } };
const ROUND = {
  role: "tools" as const,
  calls: [CALL],
  answers: [{ call: CALL, result: { document: "service.log", lines: "1-2", content: "1| first line\n2| second line" } }],
};

/** Requests as the loop sends them: with and without tools, after a tool round, and for the final answer. */
const REQUESTS: Array<[string, ModelRequest]> = [
  ["no tools", { system: SYSTEM, messages: [{ role: "user", parts: [{ text: QUESTION }] }] }],
  ["tools", { system: SYSTEM, messages: [{ role: "user", parts: [{ text: QUESTION }] }], tools: TOOLS, toolChoice: "auto" }],
  [
    "tools, after a tool round",
    { system: SYSTEM, messages: [{ role: "user", parts: [{ text: QUESTION }] }, ROUND], tools: TOOLS, toolChoice: "auto" },
  ],
  [
    "toolChoice none, after a tool round",
    { system: SYSTEM, messages: [{ role: "user", parts: [{ text: QUESTION }] }, ROUND], tools: TOOLS, toolChoice: "none" },
  ],
];

const GENERATE = { system: "You read one part of a file.", prompt: "Summarize: 1| first line", maxOutputTokens: 64 };

/** A WebLLM engine that records each request body and answers "Done.". */
function recordingEngine(bodies: Array<Record<string, unknown>>): WebLlmEngineLike {
  return {
    chat: {
      completions: {
        async create(body: Record<string, unknown>) {
          bodies.push(structuredClone(body));
          return { choices: [{ message: { content: "Done." }, finish_reason: "stop" }] };
        },
      },
    },
  };
}

/** Today the WebLLM adapter tells from the model id whether a model thinks (step 5 moves that into model records). */
const WEBLLM_MODELS = [
  { label: "thinking model", modelId: "Qwen3.5-2B-q4f16_1-MLC" },
  { label: "model without thinking", modelId: "gemma-2-2b-it-q4f16_1-MLC" },
];

/** Each request goes as it is, and with thinking off, as the loop sends an answer step, a nudge or a
 *  request with no room for thinking: the adapter takes another path for those. */
async function webLlmMatrix(texts: Texts): Promise<void> {
  for (const { label, modelId } of WEBLLM_MODELS) {
    for (const native of [false, true]) {
      const bodies: Array<Record<string, unknown>> = [];
      const adapter = createWebLlmAdapter({
        modelId,
        engine: recordingEngine(bodies),
        ...(native ? { nativeFunctionCallingModels: [modelId] } : {}),
      });
      const how = native ? "native tools" : "tools in the prompt";
      for (const [name, request] of REQUESTS) {
        if (native && !request.tools) continue;
        for (const thinkingOff of [false, true]) {
          bodies.length = 0;
          await adapter.send(thinkingOff ? { ...request, thinking: "off" } : request);
          addBody(texts, `WebLLM (${label}) › ${how} › ${name}${thinkingOff ? ", thinking off" : ""}`, bodies[0]);
        }
      }
      if (!native) {
        bodies.length = 0;
        await adapter.generateText!(GENERATE);
        addBody(texts, `WebLLM (${label}) › generateText`, bodies[0]);
      }
    }
  }
}

async function openAiMatrix(texts: Texts): Promise<void> {
  const bodies: Array<Record<string, unknown>> = [];
  const fetchImpl = (async (_url: string | URL | Request, init?: RequestInit) => {
    bodies.push(JSON.parse(String(init?.body)) as Record<string, unknown>);
    return new Response(JSON.stringify({ choices: [{ message: { role: "assistant", content: "Done." }, finish_reason: "stop" }] }), {
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;
  const adapter = createOpenAiAdapter({ baseUrl: "http://localhost:11434/v1", model: "any-model", fetch: fetchImpl });
  for (const [name, request] of REQUESTS) {
    bodies.length = 0;
    await adapter.send(request);
    addBody(texts, `OpenAI › ${name}`, bodies[0]);
  }
  bodies.length = 0;
  await adapter.generateText!(GENERATE);
  addBody(texts, "OpenAI › generateText", bodies[0]);
}

/** Runs the whole matrix: each text once, with every place it was sent from. */
export async function collectSentTexts(): Promise<SentText[]> {
  const texts = new Texts();
  await askMatrix(texts);
  await webLlmMatrix(texts);
  await openAiMatrix(texts);
  return texts.all();
}
