import { buildCsvProfile, buildLogProfile, buildOutline, looksLikeCode, looksLikeLog } from "./analyze.js";
import { resolveBudget } from "./budget.js";
import { planDocuments } from "./plan.js";
import { MemoryDocumentStore } from "./store.js";
import { buildTableProfiles, hasPipeRow } from "./tables.js";
import { estimateTokens, textSizes } from "../core/tokens.js";
import { LineIndex, normalizeText, splitLines, wrapLongLines } from "../core/text-utils.js";
import type {
  AskOptions,
  AskResult,
  Budget,
  DocumentFormat,
  DocumentMeta,
  DocumentPlan,
  DocumentStore,
  StoredDocument,
  TableProfile,
} from "./types.js";

export type IngestInput = {
  id?: string;
  name: string;
  text?: string;
  bytes?: Uint8Array;
  file?: { name?: string; type?: string; text(): Promise<string>; arrayBuffer(): Promise<ArrayBuffer> };
  mimeType?: string;
  format?: DocumentFormat;
};

const CODE_EXTENSIONS = new Set([
  "ts", "tsx", "js", "jsx", "mjs", "cjs", "py", "go", "rs", "java", "c", "cpp", "h", "hpp",
  "cs", "rb", "php", "swift", "kt", "sh", "bash", "zsh", "sql", "yaml", "yml", "toml", "css", "scss",
]);

function extensionOf(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot >= 0 ? name.slice(dot + 1).toLowerCase() : "";
}

function looksLikeJsonl(lines: readonly string[]): boolean {
  const sample = lines.slice(0, 30).map((l) => l.trim()).filter(Boolean);
  if (sample.length < 2) return false;
  let valid = 0;
  for (const line of sample) {
    if (!line.startsWith("{") || !line.endsWith("}")) return false;
    try {
      const parsed = JSON.parse(line);
      if (parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)) valid++;
    } catch {
      return false;
    }
  }
  return valid >= 2;
}

function looksLikeCsv(lines: readonly string[]): boolean {
  const sample = lines.slice(0, 10).map((l) => l.trim()).filter(Boolean);
  if (sample.length < 2) return false;
  for (const sep of [",", "\t", ";"]) {
    const counts = sample.map((l) => l.split(sep).length);
    if (counts[0]! >= 2 && counts.every((c) => c === counts[0])) return true;
  }
  return false;
}

/** Infers document format from filename extension, MIME type, and content heuristics. */
export function detectFormat(name: string, lines: readonly string[], mimeType?: string): DocumentFormat {
  const ext = extensionOf(name);
  if (ext === "log") return "log";
  if (ext === "csv" || ext === "tsv" || mimeType === "text/csv" || mimeType === "text/tab-separated-values") {
    return "csv";
  }
  if (ext === "jsonl" || ext === "ndjson") return "jsonl";
  if (ext === "json" || mimeType === "application/json") {
    return looksLikeJsonl(lines) ? "jsonl" : "json";
  }
  if (ext === "md" || ext === "markdown" || mimeType === "text/markdown") return "markdown";
  if (CODE_EXTENSIONS.has(ext)) return "code";

  if (looksLikeJsonl(lines)) return "jsonl";
  if (looksLikeLog(lines)) return "log";
  if (looksLikeCsv(lines)) return "csv";
  if (looksLikeCode(lines)) return "code";
  const trimmedFirst = (lines.find((l) => l.trim().length > 0) ?? "").trim();
  if (trimmedFirst.startsWith("# ")) return "markdown";
  return "text";
}

function defaultMimeType(format: DocumentFormat, given?: string): string {
  if (given) return given;
  switch (format) {
    case "csv":
      return "text/csv";
    case "json":
    case "jsonl":
      return "application/json";
    case "markdown":
      return "text/markdown";
    default:
      return "text/plain";
  }
}

function makeDocumentId(name: string): string {
  const slug = name
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 28) || "doc";
  const rand =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID().slice(0, 8)
      : Math.random().toString(36).slice(2, 10);
  return `${slug}-${rand}`;
}

/**
 * Normalizes raw text/bytes, wraps lines >2,000 chars, detects document format,
 * builds line-offset index, outline/log/CSV profiles, and token/byte metrics.
 */
export async function ingestDocument(input: IngestInput): Promise<StoredDocument> {
  let rawText = input.text;
  let originalBytes = 0;

  if (rawText === undefined && input.bytes) {
    originalBytes = input.bytes.byteLength;
    rawText = new TextDecoder("utf-8", { fatal: false }).decode(input.bytes);
  } else if (rawText === undefined && input.file) {
    const buf = await input.file.arrayBuffer();
    originalBytes = buf.byteLength;
    rawText = new TextDecoder("utf-8", { fatal: false }).decode(buf);
  }

  if (rawText === undefined) {
    throw new Error("ingestDocument requires text, bytes, or file.");
  }

  const normalized = normalizeText(rawText);
  const { text, wrapped, continued } = wrapLongLines(normalized);
  const lines = splitLines(text);
  const lineIndex = new LineIndex(text);
  const sizes = textSizes(text);
  if (originalBytes === 0) originalBytes = sizes.utf8;

  const format = input.format ?? detectFormat(input.name, lines, input.mimeType ?? input.file?.type);
  const mimeType = defaultMimeType(format, input.mimeType ?? input.file?.type);

  const outline = buildOutline(lines, format);
  const logProfile = format === "log" || (format === "jsonl" && looksLikeLog(lines))
    ? buildLogProfile(lines)
    : undefined;
  const csvProfile = format === "csv" ? buildCsvProfile(lines, continued) : undefined;
  // aggregate_table reads pipe tables in any file that is not a CSV.
  const tables = format === "csv" ? undefined : buildTableProfiles(lines, continued);

  const meta: DocumentMeta = {
    id: input.id ?? makeDocumentId(input.name),
    name: input.name,
    mimeType,
    format,
    bytes: originalBytes,
    textBytes: sizes.utf8,
    jsonBytes: sizes.json,
    characters: text.length,
    lines: lineIndex.lineCount,
    estimatedTokens: estimateTokens(text),
    wrappedLines: wrapped,
    ...(continued ? { lineSplits: continued } : {}),
    outline,
    ...(logProfile ? { logProfile } : {}),
    ...(csvProfile ? { csvProfile } : {}),
    ...tableFields(tables),
    previewLines: lines.slice(0, 25),
    createdAt: new Date().toISOString(),
  };

  return {
    meta,
    text,
    lineStarts: Array.from(lineIndex.starts),
  };
}

/** A meta's table fields: the profiles kept, and the count when there are more tables. */
function tableFields(found: { tables: TableProfile[]; count: number } | undefined): Pick<DocumentMeta, "tables" | "tableCount"> {
  if (!found || found.tables.length === 0) return {};
  return { tables: found.tables, ...(found.count > found.tables.length ? { tableCount: found.count } : {}) };
}

/** Metas profiled again, by the stored meta: a store may hand out a new copy of a document each time. */
const profiled = new WeakMap<DocumentMeta, DocumentMeta>();

/**
 * A file as this version profiles it. A file stored by an older version has a CSV profile without
 * its values, or no table profiles though it has a line of a pipe table: those are made again from
 * its text, once per stored meta.
 */
export function withTableProfiles(document: StoredDocument): StoredDocument {
  const { meta } = document;
  const stale =
    meta.format === "csv"
      ? meta.csvProfile !== undefined && meta.csvProfile.headerLine === undefined
      : meta.tables === undefined && hasPipeRow(document.text);
  if (!stale) return document;
  let next = profiled.get(meta);
  if (!next) {
    const lines = splitLines(document.text);
    next = meta;
    if (meta.format === "csv") {
      const csvProfile = buildCsvProfile(lines, meta.lineSplits);
      if (csvProfile) next = { ...meta, csvProfile };
    } else {
      const fields = tableFields(buildTableProfiles(lines, meta.lineSplits));
      if (fields.tables) next = { ...meta, ...fields };
    }
    profiled.set(meta, next);
  }
  return next === meta ? document : { ...document, meta: next };
}

/**
 * Browser-friendly facade wrapping a `DocumentStore` (defaults to `MemoryDocumentStore`)
 * with `ingest`, `plan`, and `ask` helpers.
 */
export function createBrowserFiles(
  store: DocumentStore = new MemoryDocumentStore(),
  askFn?: (options: AskOptions) => Promise<AskResult>,
) {
  return {
    store,
    async ingest(input: IngestInput): Promise<DocumentMeta> {
      const doc = await ingestDocument(input);
      await store.put(doc);
      return doc.meta;
    },
    get(id: string) {
      return store.get(id);
    },
    getMeta(id: string) {
      return store.getMeta(id);
    },
    readLines(id: string, startLine: number, endLine: number) {
      return store.readLines(id, startLine, endLine);
    },
    list() {
      return store.list();
    },
    delete(id: string) {
      return store.delete(id);
    },
    async plan(documentIds: string[], budget?: Partial<Budget>): Promise<DocumentPlan> {
      const resolved = resolveBudget(budget);
      const docs: StoredDocument[] = [];
      for (const id of documentIds) {
        const doc = await store.get(id);
        if (doc) docs.push(withTableProfiles(doc));
      }
      return planDocuments(docs, resolved);
    },
    async ask(options: Omit<AskOptions, "store">): Promise<AskResult> {
      if (!askFn) {
        const mod = await import("./ask.js");
        return mod.askWithHarness({ ...options, store });
      }
      return askFn({ ...options, store });
    },
  };
}
