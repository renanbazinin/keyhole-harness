import { numberLines, plural, sliceWhole, splitLines, wellFormed } from "../core/text-utils.js";
import { estimateTokens } from "../core/tokens.js";
import type { ExtraToolDefinition } from "../core/types.js";
import { DEFAULT_BROWSER_BUDGET } from "./budget.js";
import { cutText, hasTable } from "./tables.js";
import type {
  Budget,
  CsvColumnProfile,
  DocumentFormat,
  DocumentMeta,
  DocumentPlan,
  DocumentPlanDecision,
  OutlineEntry,
  StoredDocument,
} from "./types.js";

/** Total character count of decimal line numbers 1..count. */
function digitsUpTo(count: number): number {
  let digits = 0;
  for (let width = 1, first = 1; first <= count; width++, first *= 10) {
    digits += (Math.min(count, first * 10 - 1) - first + 1) * width;
  }
  return digits;
}

/**
 * Estimates tokens and bytes when a document's lines are prefixed with `"123| "`.
 */
export function numberedSize(
  meta: Pick<DocumentMeta, "estimatedTokens" | "lines" | "textBytes" | "jsonBytes">,
): { tokens: number; bytes: number } {
  const lines = Math.max(1, meta.lines);
  const digits = digitsUpTo(lines);
  return {
    tokens: Math.ceil(meta.estimatedTokens + 1.1 * digits + 1.5 * lines),
    bytes: Math.ceil((meta.jsonBytes ?? meta.textBytes * 1.08) + digits + 4 * lines),
  };
}

export const REQUEST_BYTES_MARGIN = 64 * 1024;
const CARD_PREVIEW_LINES = 8;
const CARD_OUTLINE_ENTRIES = 12;
const CARD_COLUMNS = 10;
const CARD_TABLES = 3;
const CARD_TABLE_COLUMNS = 6;
/** A text column lists its values on the card when it has at most this many, */
const CARD_VALUES = 12;
/** whole values in at most this many characters; the rest are counted. */
const CARD_VALUE_CHARACTERS = 120;
/** How long a column name is on a card. */
const CARD_NAME = 60;
/** A card's tables (a CSV's columns and the pipe tables) get a 24th of the window, in tokens. */
const CARD_TABLE_SHARE = 24;

/**
 * The formats that had tables before tables were found by content.
 * @deprecated A file has a table by its content: use `hasTable(meta)`.
 */
export const TABLE_FORMATS: ReadonlySet<DocumentFormat> = new Set<DocumentFormat>(["csv", "markdown"]);

/** The tokens a card gives its tables, by the window. */
export const cardTableTokens = (budget: Pick<Budget, "contextTokens">): number =>
  Math.max(64, Math.floor(budget.contextTokens / CARD_TABLE_SHARE));

export function formatCount(value: number): string {
  if (value >= 1_000_000 || Math.round(value / 1_000) >= 1_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (value >= 10_000) return `${Math.round(value / 1_000)}K`;
  return value.toLocaleString("en-US");
}

export function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024 || Math.round(bytes / 1024) >= 1024) {
    return `${Number((bytes / 1024 / 1024).toFixed(1))} MB`;
  }
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${bytes} B`;
}

export function frameMark(id: string): string {
  let hash = 0x811c9dc5;
  for (let index = 0; index < id.length; index++) {
    hash = Math.imul(hash ^ id.charCodeAt(index), 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, "0");
}

export function numberedText(text: string): string {
  if (!text) return "";
  return numberLines(splitLines(text), 1);
}

export function renderInline(meta: DocumentMeta, text: string, withId = false): string {
  const mark = frameMark(meta.id);
  const numbered = numberedText(text);
  return [
    `--- Attached file [mark ${mark}]: ${JSON.stringify(meta.name)} (${meta.format}, ${meta.lines.toLocaleString("en-US")} ${plural(meta.lines, "line")}${withId ? `; document_id ${meta.id}` : ""}; ends at mark ${mark}) ---`,
    numbered,
    `--- End attached file [mark ${mark}] ---`,
  ].join("\n");
}

/** A column name on a card: on one line, and cut, with "…", when long. */
const cardName = (name: string): string => cutText(name.replace(/[\s\u0000-\u001f]+/g, " ").trim(), CARD_NAME);

/** A cell on a card: in quotes as it is (no escapes), its spaces and line breaks made one space. */
const cardValue = (value: string): string => `"${value.replace(/[\s\u0000-\u001f]+/g, " ").trim()}"`;

/**
 * A table column on one card line: a number or date column shows its range. A text column lists its
 * values when it has at most 12 (as many whole values as fit, then how many more); else, or without
 * `values`, it shows how many it has, and two samples in a table of more than 12 rows. In a table of
 * at most 12 rows a list as long as the table reads as its rows: a column lists its values only when
 * they are its rows' values, one for each row. `detail` 1 lists no values, and 2 shows no samples.
 */
function columnLine(column: CsvColumnProfile, rows: number, detail: 0 | 1 | 2): string {
  const name = cardName(column.name);
  if (column.min !== undefined && column.max !== undefined) {
    return `  ${name} (${column.type} [${column.min}..${column.max}])`;
  }
  if (column.type === "empty") return `  ${name} (empty)`;
  const list = column.values;
  const small = rows <= CARD_VALUES;
  if (detail === 0 && list && list.length > 0 && list.length <= CARD_VALUES && (!small || (list.length === rows && column.nonEmpty === rows))) {
    const shown: string[] = [];
    let characters = 0;
    for (const value of list) {
      const quoted = cardValue(value);
      characters += quoted.length + 2;
      if (characters > CARD_VALUE_CHARACTERS + 2) break;
      shown.push(quoted);
    }
    if (shown.length > 0) {
      const more = list.length > shown.length ? `, +${list.length - shown.length} more` : "";
      return `  ${name} (${column.type}): ${shown.join(", ")}${more}`;
    }
  }
  const distinct = `${column.distinctEstimate.toLocaleString("en-US")}${column.distinctCapped ? "+" : ""} distinct`;
  const samples = detail < 2 && !small ? column.samples.slice(0, 2).map(cardValue) : [];
  return `  ${name} (${column.type}, ${distinct})${samples.length > 0 ? ` e.g. ${samples.join(", ")}` : ""}`;
}

/** How much a card says of its tables: column lines with values (0), with samples only (1), with
 *  counts only (2); the column names on the table's line (3); the table's line alone (4). */
type TableDetail = 0 | 1 | 2 | 3 | 4;

/** The lines of a card about a file's tables: a CSV's columns and the first 3 pipe tables. */
function tableLines(meta: DocumentMeta, detail: TableDetail): string[] {
  const out: string[] = [];
  const section = (title: string, rows: number, columns: readonly CsvColumnProfile[], most: number) => {
    const more = columns.length > most ? columns.length - most : 0;
    if (detail === 3 || detail === 4) {
      const names = detail === 3 ? `: ${columns.slice(0, most).map((column) => cardName(column.name)).join(", ")}${more ? `, +${more} more` : ""}` : "";
      out.push(`${title}${names}`);
      return;
    }
    out.push(`${title}:`);
    for (const column of columns.slice(0, most)) out.push(columnLine(column, rows, detail));
    if (more) out.push(`  ... +${more} more columns`);
  };
  if (meta.csvProfile) {
    const c = meta.csvProfile;
    section(`CSV (${c.rowCount} rows, ${c.columnCount} cols, sep=${JSON.stringify(c.separator)})`, c.rowCount, c.columns, CARD_COLUMNS);
  }
  // Each pipe table by the number aggregate_table's `table` takes.
  const tables = meta.tables ?? [];
  for (const table of tables.slice(0, CARD_TABLES)) {
    section(
      `Table ${table.table} (lines ${table.line}-${table.lastLine}, ${table.rows} ${plural(table.rows, "row")}, ${table.columns.length} cols)`,
      table.rows,
      table.columns,
      CARD_TABLE_COLUMNS,
    );
  }
  const count = meta.tableCount ?? tables.length;
  if (count > CARD_TABLES) out.push(`... +${count - CARD_TABLES} more tables`);
  return out;
}

export function outlineLines(outline: OutlineEntry[]): string[] {
  let top = Number.POSITIVE_INFINITY;
  for (const entry of outline) if (entry.level < top) top = entry.level;
  return outline.map((entry) => `L${entry.line} ${"  ".repeat(Math.max(0, entry.level - top))}${entry.title}`);
}

export function estimateParts(
  meta: Pick<DocumentMeta, "estimatedTokens" | "lines" | "textBytes" | "jsonBytes">,
  budget: Budget,
): number {
  const lines = Math.max(1, meta.lines);
  const { tokens, bytes } = numberedSize(meta);
  const room = (limit: number, size: number) => Math.max(1, limit - size / lines / 2);
  const maxBytes = Math.floor(budget.maxRequestBytes * 0.8);
  return Math.max(
    1,
    Math.ceil(Math.max(tokens / room(budget.mapChunkTokens, tokens), bytes / room(maxBytes, bytes))),
  );
}

export function canBeReadWhole(
  meta: Pick<DocumentMeta, "estimatedTokens" | "lines" | "textBytes" | "jsonBytes">,
  budget: Budget,
): boolean {
  const parts = estimateParts(meta, budget);
  return !Number.isFinite(parts) || parts <= budget.maxMapChunks * 1.05;
}

/**
 * Renders a compact small-LLM-friendly card (~180–350 tokens) summarizing a document
 * that exceeded the inline threshold so the model can inspect it via tools. Its tables get
 * `tableTokens` (planDocuments gives a 24th of the window): with less, they show less detail.
 */
export function renderCard(
  meta: DocumentMeta,
  headLines: readonly string[] = meta.previewLines,
  wholeRead: "offered" | "too_large" | "not_offered" = "offered",
  tableTokens = cardTableTokens(DEFAULT_BROWSER_BUDGET),
): string {
  const how =
    wholeRead === "offered"
      ? "NOT in context. Use tools to search, read lines, or analyze whole."
      : wholeRead === "too_large"
        ? "NOT in context. Use tools to search or read lines (too large for whole-read)."
        : "NOT in context. Use tools to search or read lines.";

  const out: string[] = [
    `--- Large file: ${meta.name} (document_id: ${meta.id}) ---`,
    `${meta.format} · ${formatBytes(meta.bytes)} · ${meta.lines.toLocaleString("en-US")} lines · ~${formatCount(meta.estimatedTokens)} tokens`,
    how,
  ];

  if (meta.logProfile) {
    const p = meta.logProfile;
    const levels = Object.entries(p.levels)
      .map(([lvl, cnt]) => `${lvl}:${cnt}`)
      .join(" ");
    if (levels) out.push(`Levels: ${levels}`);
    if (p.firstTimestamp) out.push(`Span: ${p.firstTimestamp} -> ${p.lastTimestamp ?? p.firstTimestamp}`);
    if (p.topIssues.length > 0) {
      out.push("Top issues:");
      for (const issue of p.topIssues.slice(0, 5)) {
        out.push(`  [${issue.level} x${issue.count} L${issue.firstLine}] ${sliceWhole(wellFormed(issue.template), 95)}`);
      }
    }
  }

  // The tables, in as much detail as their share of the window holds.
  let tables = tableLines(meta, 0);
  for (const detail of [1, 2, 3, 4] as const) {
    if (estimateTokens(tables.join("\n")) <= tableTokens) break;
    tables = tableLines(meta, detail);
  }
  out.push(...tables);

  if (meta.outline.length > 0) {
    const shown = meta.outline.slice(0, CARD_OUTLINE_ENTRIES);
    out.push(`Outline (${shown.length}/${meta.outline.length}):`);
    for (const line of outlineLines(shown)) {
      out.push(`  ${sliceWhole(line, 90)}`);
    }
  }

  const preview = headLines.slice(0, CARD_PREVIEW_LINES);
  if (preview.length > 0) {
    out.push("Preview:");
    for (let i = 0; i < preview.length; i++) {
      out.push(`  ${i + 1}| ${sliceWhole(preview[i] ?? "", 120)}`);
    }
  }
  out.push(`--- End file card: ${meta.name} ---`);
  return out.join("\n");
}

/**
 * Lean (<500 tokens) tool usage guide tailored for small LLMs, following HARNESS-LESSONS M1:
 * exact/regex search for counts & lists, group_by for grouped counts, aggregate_table for CSVs.
 */
export function renderToolGuide(
  searchable: readonly DocumentMeta[],
  options: {
    hasTables?: boolean;
    hasWholeRead?: boolean;
    extraTools?: readonly ExtraToolDefinition[];
  } = {},
): string {
  if (searchable.length === 0 && !options.hasTables && (!options.extraTools || options.extraTools.length === 0)) {
    return "";
  }
  const lines: string[] = [];
  if (searchable.length > 0) {
    lines.push(
      `Large files (${searchable.map((m) => `${JSON.stringify(m.name)} id=${m.id}`).join(", ")}) use cards. Inspect them with tools:`,
      "- search_document: mode='exact'|'regex' returns exact total_matching_lines; use group_by ('shape'|'hour'|'minute'|'day'|'capture') for counts; mode='keywords' ranks passages.",
      "- read_document: read exact line ranges (negative start_line tails last N lines).",
      "- get_document_overview: full outline, log/CSV profile, head & tail.",
    );
    if (options.hasTables) {
      lines.push("- aggregate_table: exact sum/avg/min/max/count_distinct/group_by over CSV or pipe tables.");
    }
    if (options.hasWholeRead) {
      lines.push("- analyze_whole_document: slow whole-file map-reduce; use only for full summaries/timelines, not counts.");
    }
  } else if (options.hasTables) {
    lines.push("- aggregate_table: use for exact counts, sums, averages, and grouping over inline tables/CSVs.");
  }

  if (options.extraTools && options.extraTools.length > 0) {
    if (searchable.length === 0 && !options.hasTables) {
      lines.push("Optional tools (use only if computation or execution is needed):");
    }
    for (const extra of options.extraTools) {
      lines.push(`- ${extra.declaration.name}: ${sliceWhole(extra.declaration.description, 140)}`);
    }
  }

  if (searchable.length > 0 || options.hasTables) {
    lines.push("Cite evidence as (filename L123) or (filename L10-L20). Never guess unread lines.");
  }
  lines.push(
    "For normal chat, greetings, math, coding, or general questions not requiring tools, answer directly in the user's language without calling tools.",
  );
  return lines.join("\n");
}

/**
 * Smallest-first planner using `budget.inlineTokens` (default 5,000 tokens).
 * Accepts either `StoredDocument[]` (renders full inline blocks + compact cards) or `DocumentMeta[]`.
 */
export function planDocuments(
  documents: readonly (StoredDocument | DocumentMeta)[],
  budget: Budget,
  base: { tokens?: number; bytes?: number } = {},
): DocumentPlan {
  const items = documents.map((d) => ("meta" in d ? { meta: d.meta, text: d.text } : { meta: d, text: "" }));
  const sorted = [...items].sort((a, b) => a.meta.estimatedTokens - b.meta.estimatedTokens);

  const contextRoom = Math.max(0, budget.contextTokens - budget.reservedTokens - (base.tokens ?? 0));
  const tokenRoom = Math.min(budget.inlineTokens, contextRoom);
  const byteRoom = Math.max(0, budget.maxRequestBytes - REQUEST_BYTES_MARGIN - (base.bytes ?? 0));

  const inline: DocumentMeta[] = [];
  const searchable: DocumentMeta[] = [];
  const cards: Record<string, string> = {};
  const decisions: DocumentPlanDecision[] = [];

  let inlineTokens = 0;
  let inlineBytes = 0;
  let totalDocumentTokens = 0;

  for (const { meta, text } of sorted) {
    totalDocumentTokens += meta.estimatedTokens;
    const size = numberedSize(meta);
    const fitsThreshold = meta.estimatedTokens <= budget.inlineTokens;
    const fitsRoom = inlineTokens + size.tokens <= tokenRoom && inlineBytes + size.bytes <= byteRoom;

    if (fitsThreshold && fitsRoom) {
      inline.push(meta);
      inlineTokens += size.tokens;
      inlineBytes += size.bytes;
      cards[meta.id] = renderInline(meta, text, hasTable(meta));
      decisions.push({
        documentId: meta.id,
        name: meta.name,
        format: meta.format,
        lines: meta.lines,
        estimatedTokens: meta.estimatedTokens,
        placement: "inline",
        reason: `<= ${budget.inlineTokens.toLocaleString("en-US")} tok threshold (${meta.estimatedTokens.toLocaleString("en-US")} tok)`,
      });
    } else {
      searchable.push(meta);
      const wholeMode = canBeReadWhole(meta, budget) ? "offered" : "too_large";
      cards[meta.id] = renderCard(meta, meta.previewLines, wholeMode, cardTableTokens(budget));
      decisions.push({
        documentId: meta.id,
        name: meta.name,
        format: meta.format,
        lines: meta.lines,
        estimatedTokens: meta.estimatedTokens,
        placement: "card",
        reason: !fitsThreshold
          ? `> ${budget.inlineTokens.toLocaleString("en-US")} tok threshold (${meta.estimatedTokens.toLocaleString("en-US")} tok)`
          : `Remaining context room insufficient (${tokenRoom - inlineTokens} tok left)`,
      });
    }
  }

  return {
    inline,
    searchable,
    inlineTokens,
    inlineBytes,
    totalDocumentTokens,
    inlineThreshold: budget.inlineTokens,
    cards,
    decisions,
  };
}
