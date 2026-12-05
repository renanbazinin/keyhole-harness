// Small fixed documents and short builders for the golden scenarios.
import {
  ingestDocument,
  MemoryDocumentStore,
  ModelRequestError,
  type ChatMessage,
  type ExtraToolDefinition,
  type StoredDocument,
  type ToolCall,
  type ToolResult,
} from "../../src/index.js";
import { note } from "./record.js";

/** Log lines: ERROR on every 29th line, WARN on every 13th. 160 of them are a card. */
function logText(count = 160): string {
  const lines: string[] = [];
  for (let i = 1; i <= count; i++) {
    const minute = String(Math.floor(i / 60)).padStart(2, "0");
    const second = String(i % 60).padStart(2, "0");
    const level = i % 29 === 0 ? "ERROR" : i % 13 === 0 ? "WARN" : "INFO";
    const message =
      level === "ERROR"
        ? `payment failed for order ${1000 + i} code=E${i % 7}`
        : level === "WARN"
          ? `slow query took ${100 + i}ms on shard ${i % 5}`
          : `request ${i} served path=/api/items/${i % 23} status=200`;
    lines.push(`2026-03-01T10:${minute}:${second}Z ${level} ${message}`);
  }
  return lines.join("\n");
}

/** A header and 260 rows: a card. */
function csvText(): string {
  const regions = ["north", "south", "east", "west"];
  const products = ["widget", "gadget", "gizmo"];
  const lines = ["id,region,product,amount,date"];
  for (let i = 1; i <= 260; i++) {
    lines.push(`${i},${regions[i % 4]},${products[i % 3]},${(i * 7) % 250},2026-0${1 + (i % 9)}-1${i % 10}`);
  }
  return lines.join("\n");
}

/** 20 sections with headings, and a pipe table in the first: a card. */
function mdText(): string {
  const lines = ["# Operations handbook", ""];
  for (let s = 1; s <= 20; s++) {
    lines.push(`## Section ${s}: procedure ${s}`, "");
    for (let p = 1; p <= 9; p++) {
      lines.push(
        `Step ${p} of procedure ${s}: verify the checklist item ${s}.${p} and record the outcome in the shared register before moving on.`,
      );
    }
    if (s === 1) {
      lines.push("", "| team | tickets | hours |", "| --- | --- | --- |", "| alpha | 12 | 30 |", "| beta | 7 | 18 |", "| alpha | 3 | 9 |");
    }
    lines.push("");
  }
  return lines.join("\n");
}

const NOTES = [
  "Project notes",
  "The launch is on Friday.",
  "Budget approved: 12,000 USD.",
  "Owner: Dana.",
  "Risk: vendor delay.",
  "Next review on Monday.",
].join("\n");

const FILES = {
  log: { name: "app.log", text: logText() },
  // The first 40 lines: for whole-file reads, where every line goes to generateText.
  short: { name: "short.log", text: logText(40) },
  csv: { name: "orders.csv", text: csvText() },
  md: { name: "handbook.md", text: mdText() },
  notes: { name: "notes.txt", text: NOTES },
  sales: { name: "sales.csv", text: "region,amount\nnorth,10\nsouth,20\nnorth,5\neast,7" },
  memo: { name: "memo.md", text: "# Memo\n\n| team | tickets |\n| --- | --- |\n| alpha | 12 |\n| beta | 7 |\n| alpha | 3 |" },
  empty: { name: "empty.txt", text: "" },
};
export type FileKey = keyof typeof FILES;

/** A fixture document: its key is its id, and its creation time is fixed. */
export async function fixture(key: FileKey): Promise<StoredDocument> {
  const document = await ingestDocument({ id: key, ...FILES[key] });
  document.meta.createdAt = "2026-01-01T00:00:00.000Z";
  return document;
}

export async function storeWith(...keys: FileKey[]): Promise<MemoryDocumentStore> {
  const store = new MemoryDocumentStore();
  for (const key of keys) await store.put(await fixture(key));
  return store;
}

export const user = (text: string): ChatMessage[] => [{ role: "user", text }];

export const call = (name: string, args: Record<string, unknown>, id?: string): ToolCall => ({
  ...(id ? { id } : {}),
  name,
  args,
});

export const read = (from: number, to?: number, id?: string, document = "log"): ToolCall =>
  call("read_document", { document_id: document, start_line: from, ...(to !== undefined ? { end_line: to } : {}) }, id);

/** A tool call written as text, the way small models do. */
export const tag = (name: string, args: Record<string, unknown>): string =>
  `<tool_call>${JSON.stringify({ name, arguments: args })}</tool_call>`;

// Model errors. The retryable one names a wait of 1 ms, so that retries are immediate.
export const overflow = () => new ModelRequestError("maximum context length is 8192 tokens, input token count is 9000", 400);
export const server = () => new ModelRequestError("Upstream overloaded", 503, { retryAfterMs: 1 });
export const auth = () => new ModelRequestError("Invalid API key", 401);

/** A toy extra tool. Its describe and execute calls go into the record of the running ask. */
export function tool(
  name: string,
  run: (args: Record<string, unknown>, context: { signal?: AbortSignal }) => unknown,
  describe?: (args: Record<string, unknown>) => string,
): ExtraToolDefinition {
  const definition: ExtraToolDefinition = {
    declaration: {
      name,
      description: `Toy tool ${name}.`,
      parameters: { type: "object", properties: { text: { type: "string" } } },
    },
    async execute(args, context) {
      const given = Object.entries(context).map(([key, value]) => `${key}:${typeof value}`);
      note(`tool ${name}.execute this=${this === definition ? "tool" : "other"} context=${given.join(",")}`, args);
      return (await run(args, context)) as ToolResult;
    },
  };
  if (describe) {
    definition.describe = function (args) {
      note(`tool ${name}.describe this=${this === definition ? "tool" : "other"}`, args);
      return describe(args);
    };
  }
  return definition;
}
