import {
  AGGREGATE_OPS,
  aggregateTable,
  FILTER_OPS,
  filterOpOf,
  MAX_SHOWN_GROUPS,
  type AggregateRequest,
  type AggregateResult,
  type FilterOp,
} from "./aggregate.js";
import { withTableProfiles } from "./ingest.js";
import { plainCut } from "../core/masking.js";
import {
  analyzeWholeDocument,
  MAX_ITEM_LABELS,
  MAX_LABEL_CHARACTERS,
  type FilterMatchingOptions,
  type WholeDocumentResult,
  type WholeItemsResult,
} from "./map-reduce.js";
import { formatBytes, outlineLines } from "./plan.js";
import { MemoryDocumentStore } from "./store.js";
import { GROUP_BY_VALUES, searchDocument, searchTerms, type GroupBy, type GroupResult, type LineMatch, type RankedPassage } from "./search.js";
import { cutText } from "./tables.js";
import { foldCase, LineIndex, numberLines, plural, sliceWhole, stepLine, wellFormedJson } from "../core/text-utils.js";
import type {
  ExtraToolDefinition,
  GenerateText,
  ModelUsage,
  ToolCall,
  ToolDeclaration,
  ToolResult,
} from "../core/types.js";
import type { Budget, CsvColumnProfile, DocumentStore, StoredDocument } from "./types.js";

export const TOOL_NAMES = {
  search: "search_document",
  read: "read_document",
  overview: "get_document_overview",
  aggregate: "aggregate_table",
  analyze: "analyze_whole_document",
} as const;

const DEFAULT_READ_LINES = 150;
const MAX_READ_LINES = 500;
const DEFAULT_GREP_RESULTS = 20;
const MAX_GREP_RESULTS = 50;
const DEFAULT_GROUPS = 50;
const MAX_GROUPS = 200;
export const LEAST_RESULT_CHARACTERS = 500;
export const MAX_WHOLE_DOCUMENT_READS = 2;

const documentIdParam = {
  type: "string" as const,
  description: "The document_id from the file's card.",
};

export const BUILTIN_DECLARATIONS: Record<keyof typeof TOOL_NAMES, ToolDeclaration> = {
  search: {
    name: TOOL_NAMES.search,
    description:
      "Search a file. mode='exact' or 'regex' counts every matching line in total_matching_lines (with auto-context boost when 1-3 matches). Pass group_by ('minute'|'hour'|'day'|'shape'|'capture') for grouped counts. mode='keywords' ranks passages with BM25. Use from_line/to_line or next_from_line to page, order='last' for trailing matches.",
    parameters: {
      type: "object",
      properties: {
        document_id: documentIdParam,
        query: { type: "string", description: "Keywords, exact text, or JavaScript regex." },
        mode: { type: "string", enum: ["keywords", "exact", "regex"], description: "Defaults to keywords." },
        max_results: { type: "integer", description: "Max matches/groups/passages to return." },
        context_lines: { type: "integer", description: "exact/regex only: context lines before/after (0-15)." },
        case_sensitive: { type: "boolean", description: "exact/regex only. Defaults to false." },
        whole_word: { type: "boolean", description: "exact only: Unicode-aware whole word match." },
        from_line: { type: "integer", description: "1-based start line (pass next_from_line to page)." },
        to_line: { type: "integer", description: "1-based end line." },
        order: { type: "string", enum: ["first", "last"], description: "'last' returns trailing matches." },
        group_by: {
          type: "string",
          enum: [...GROUP_BY_VALUES],
          description: "exact/regex only: count by 'minute', 'hour', 'day', 'shape', or regex 'capture'.",
        },
      },
      required: ["document_id", "query"],
    },
  },
  read: {
    name: TOOL_NAMES.read,
    description:
      "Read numbered lines from a file. Supports negative start_line (e.g. -50) to tail the last N lines.",
    parameters: {
      type: "object",
      properties: {
        document_id: documentIdParam,
        start_line: {
          type: "integer",
          description: "1-based start line, or negative (-N) to read the last N lines.",
        },
        end_line: { type: "integer", description: "1-based inclusive end line." },
      },
      required: ["document_id", "start_line"],
    },
  },
  overview: {
    name: TOOL_NAMES.overview,
    description: "Get full outline (headings or code symbols), log/CSV profile, and first & last lines of a file.",
    parameters: {
      type: "object",
      properties: { document_id: documentIdParam },
      required: ["document_id"],
    },
  },
  aggregate: {
    name: TOOL_NAMES.aggregate,
    description:
      "Compute exact count, sum:col, avg:col, min:col, max:col, count_distinct:col over CSV/TSV or Markdown tables, with filters, group_by, and order_by.",
    parameters: {
      type: "object",
      properties: {
        document_id: documentIdParam,
        table: { type: "string", description: "Table number (1-based). Defaults to 1." },
        metrics: {
          type: "array",
          items: { type: "string" },
          description: "e.g. ['count', 'sum:revenue', 'avg:units'].",
        },
        group_by: {
          type: "array",
          items: { type: "string" },
          description: "Up to 3 columns (supports date:year, date:month, date:day).",
        },
        filters: {
          type: "array",
          items: {
            type: "object",
            properties: {
              column: { type: "string" },
              op: { type: "string", enum: [...FILTER_OPS] },
              value: { type: "string" },
            },
            required: ["column", "op"],
          },
        },
        order_by: { type: "string", enum: ["metric", "key"] },
        limit: { type: "integer" },
        header_rows: { type: "integer" },
      },
      required: ["document_id"],
    },
  },
  analyze: {
    name: TOOL_NAMES.analyze,
    description:
      "Read an entire file (or filtered lines via lines_matching) in parts for summaries, timelines, or verified item extraction (output='items').",
    parameters: {
      type: "object",
      properties: {
        document_id: documentIdParam,
        task: { type: "string", description: "Complete analysis task." },
        output: { type: "string", enum: ["answer", "items"] },
        labels: { type: "array", items: { type: "string" } },
        lines_matching: {
          type: "object",
          description: "Optional filter-then-map: { query, mode, context_lines }.",
          properties: {
            query: { type: "string" },
            mode: { type: "string", enum: ["exact", "regex", "keywords"] },
            context_lines: { type: "integer" },
          },
          required: ["query"],
        },
      },
      required: ["document_id", "task"],
    },
  },
};

function integer(value: unknown, fallback: number, min: number, max: number): number {
  const num = typeof value === "number" ? value : typeof value === "string" && value.trim() ? Number(value) : Number.NaN;
  return Math.min(max, Math.max(min, Math.trunc(Number.isFinite(num) ? num : fallback)));
}

function flag(value: unknown): boolean {
  if (value === true || value === 1) return true;
  return typeof value === "string" && /^\s*(?:true|1)\s*$/i.test(value);
}

function stringList(value: unknown, name: string): string[] | undefined {
  if (value === undefined || value === null || value === "") return undefined;
  const list = Array.isArray(value) ? value : [value];
  return list.map((item, at) => {
    if (typeof item === "string" || typeof item === "number") return String(item);
    throw new Error(`${name} must be a list of strings, and item ${at + 1} is not a string.${name === "metrics" ? metricHint(item) : ""}`);
  });
}

const COLUMN_KEYS: readonly string[] = ["column", "col", "field", "column_name"];

/** For a metric sent as an object, such as {"op": "sum", "column": "revenue"}: the string to send. The
 *  column is the value of a column key, else the one text that is not the op; else there is no hint. */
function metricHint(item: unknown): string {
  if (item === null || typeof item !== "object") return "";
  const entries = Object.entries(item).filter((entry): entry is [string, string] => typeof entry[1] === "string");
  const isOp = (text: string) => (AGGREGATE_OPS as readonly string[]).includes(text.trim().toLowerCase());
  const opEntry = entries.find(([key, text]) => !COLUMN_KEYS.includes(key.toLowerCase()) && isOp(text));
  if (opEntry === undefined) return "";
  const op = opEntry[1].trim().toLowerCase();
  const others = entries.filter((entry) => entry !== opEntry);
  const column = (others.find(([key]) => COLUMN_KEYS.includes(key.toLowerCase())) ?? (others.length === 1 ? others[0] : undefined))?.[1];
  const metric = op === "count" ? "count" : column?.trim() ? `${op}:${column.trim()}` : "";
  return metric ? ` Write it as the string ${JSON.stringify(metric)}.` : "";
}

function groupByOf(value: unknown): GroupBy | undefined {
  if (value === undefined || value === null || value === "" || value === "none") return undefined;
  if (typeof value === "string" && (GROUP_BY_VALUES as readonly string[]).includes(value)) return value as GroupBy;
  throw new Error(`group_by must be one of ${GROUP_BY_VALUES.map((v) => `"${v}"`).join(", ")}.`);
}

function searchMode(mode: unknown): "keywords" | "exact" | "regex" {
  return mode === "exact" || mode === "regex" ? mode : "keywords";
}

function trimContextStep(matches: LineMatch[]): boolean {
  let trimmedAny = false;
  for (const m of matches) {
    if (m.before && m.before.length > 0) {
      m.before.shift();
      trimmedAny = true;
    }
    if (m.after && m.after.length > 0) {
      m.after.pop();
      trimmedAny = true;
    }
  }
  return trimmedAny;
}

function fit(result: ToolResult, listKey: string | null, limit: number): ToolResult {
  if (JSON.stringify(result).length <= limit) return result;
  const list = listKey ? result[listKey] : undefined;
  if (Array.isArray(list)) {
    const before = typeof result.note === "string" ? `${result.note} ` : "";

    if (listKey === "matches" && list.length > 0) {
      const kept: LineMatch[] = (list as LineMatch[]).map((m) => ({
        ...m,
        ...(m.before ? { before: [...m.before] } : {}),
        ...(m.after ? { after: [...m.after] } : {}),
      }));
      const buildMatches = (contextTrimmed: boolean): ToolResult => {
        const dropped = kept.length < list.length;
        const total =
          typeof result.total_matching_lines === "number"
            ? result.total_matching_lines
            : list.length;
        const lastLine = kept.at(-1)?.line;
        const nextCursor =
          dropped && lastLine !== undefined && kept.length < total
            ? { next_from_line: lastLine + 1 }
            : {};
        const note = dropped
          ? `${before}Showing ${kept.length} of ${list.length} results to fit size limit.`
          : contextTrimmed
            ? `${before}Context lines trimmed to fit size limit.`
            : result.note;
        return {
          ...result,
          ...nextCursor,
          ...(note ? { note } : {}),
          matches: kept,
        };
      };

      // For 1-3 matches (e.g. auto-context boost), preserve all matches by trimming outer context first.
      let contextTrimmed = false;
      if (kept.length <= 3) {
        while (JSON.stringify(buildMatches(contextTrimmed)).length > limit && trimContextStep(kept)) {
          contextTrimmed = true;
        }
        if (JSON.stringify(buildMatches(contextTrimmed)).length <= limit) {
          return buildMatches(contextTrimmed);
        }
      }

      while (kept.length > 1 && JSON.stringify(buildMatches(contextTrimmed)).length > limit) {
        kept.pop();
      }
      while (JSON.stringify(buildMatches(contextTrimmed)).length > limit && trimContextStep(kept)) {
        contextTrimmed = true;
      }
      if (JSON.stringify(buildMatches(contextTrimmed)).length <= limit) {
        return buildMatches(contextTrimmed);
      }
    }

    const kept = [...list];
    const makeNote = () =>
      `${before}Showing ${kept.length} of ${list.length} results to fit size limit.`;
    const trimmed = () => ({ ...result, [listKey!]: kept, note: makeNote() });
    while (kept.length > 1 && JSON.stringify(trimmed()).length > limit) kept.pop();
    if (JSON.stringify(trimmed()).length <= limit) return trimmed();
    if (listKey === "passages" && kept.length === 1) {
      const shorter = shortenPassage(result, kept[0] as RankedPassage, list.length, before, limit);
      if (shorter) return shorter;
    }
  }
  return plainCut(result, limit);
}

/** A keyword result whose one passage is still too long: keeps the line with the most search terms
 *  whole, and as many lines after and before it as fit; a line too long alone, the stretch of it
 *  around its first search term. */
function shortenPassage(
  result: ToolResult,
  passage: RankedPassage,
  total: number,
  before: string,
  limit: number,
): ToolResult | undefined {
  if (typeof passage.text !== "string") return undefined;
  const lines = passage.text.split("\n");
  const numberOf = (line: string) => Number(/^(\d+)\|/.exec(line)?.[1]);
  if (!lines.every((line) => Number.isFinite(numberOf(line)))) return undefined;
  const terms = searchTerms(typeof result.query === "string" ? result.query : "").flatMap((t) => t.variants);
  const hits = (line: string) => {
    const text = foldCase(line.replace(/^\d+\|/, ""));
    return terms.filter((term) => text.includes(term)).length;
  };
  const scores = lines.map(hits);
  const best = scores.indexOf(Math.max(...scores));
  const more = total > 1 ? ` Showing 1 of ${total} results.` : "";
  const build = (first: number, last: number): ToolResult => {
    const from = numberOf(lines[first]!);
    const to = numberOf(lines[last]!);
    return {
      ...result,
      passages: [{ ...passage, from, to, text: lines.slice(first, last + 1).join("\n") }],
      note: `${before}Passage cut to lines ${from}-${to} to fit size limit.${more}`,
    };
  };
  const fits = (first: number, last: number) => JSON.stringify(build(first, last)).length <= limit;
  if (!fits(best, best)) {
    const line = lines[best]!;
    const n = numberOf(line);
    const prefix = /^\d+\|\s?/.exec(line)![0];
    const body = line.slice(prefix.length);
    // foldCase keeps the length, so a place in the folded line is the same place in the line.
    const folded = foldCase(body);
    const positions = terms.map((term) => folded.indexOf(term)).filter((i) => i >= 0);
    const hit = positions.length > 0 ? Math.min(...positions) : 0;
    const low = (at: number) => at > 0 && at < body.length && /[\udc00-\udfff]/.test(body[at]!);
    const part = (width: number): ToolResult => {
      let start = Math.max(0, Math.min(hit - Math.floor(width / 3), body.length - width));
      let end = Math.min(body.length, start + width);
      // Not inside a pair of UTF-16 units.
      if (low(start)) start++;
      if (low(end)) end--;
      const text = `${prefix}${start > 0 ? "…" : ""}${body.slice(start, end)}${end < body.length ? "…" : ""}`;
      return {
        ...result,
        passages: [{ ...passage, from: n, to: n, text }],
        note: `${before}Passage cut to part of line ${n} to fit size limit.${more}`,
      };
    };
    let lo = 0;
    let hi = body.length;
    while (lo < hi) {
      const mid = Math.ceil((lo + hi) / 2);
      if (JSON.stringify(part(mid)).length <= limit) lo = mid;
      else hi = mid - 1;
    }
    return lo >= 40 ? part(lo) : undefined;
  }
  let first = best;
  let last = best;
  for (let grew = true; grew; ) {
    grew = false;
    if (last + 1 < lines.length && fits(first, last + 1)) (last++, (grew = true));
    if (first > 0 && fits(first - 1, last)) (first--, (grew = true));
  }
  return build(first, last);
}

export function fitAnswer(result: ToolResult, limit: number): ToolResult {
  if (JSON.stringify(result).length <= limit) return result;
  if (typeof result.answer === "string") {
    let lo = 0;
    let hi = result.answer.length;
    const cutAt = (keep: number): ToolResult => ({
      ...result,
      answer: `${sliceWhole(result.answer as string, keep)}…`,
      answer_shortened: "Shortened to fit context budget.",
    });
    while (lo < hi) {
      const mid = Math.ceil((lo + hi) / 2);
      if (JSON.stringify(cutAt(mid)).length <= limit) lo = mid;
      else hi = mid - 1;
    }
    return fit(cutAt(lo), null, limit);
  }
  if (Array.isArray(result.items)) return fit(result, "items", limit);
  if (Array.isArray(result.matches)) return fit(result, "matches", limit);
  if (Array.isArray(result.passages)) return fit(result, "passages", limit);
  if (Array.isArray(result.groups)) return fit(result, "groups", limit);
  return fit(result, null, limit);
}

function groupedResult(base: ToolResult, counted: GroupResult, shown: number, limit: number): ToolResult {
  const byTime = base.group_by === "minute" || base.group_by === "hour" || base.group_by === "day";
  const all = counted.groups.map(({ key, count, firstLine, lastLine }) => ({
    key,
    count,
    first_line: firstLine,
    last_line: lastLine,
  }));
  const largest = byTime ? [...all].sort((a, b) => b.count - a.count) : all;
  const pick = (kept: number) =>
    byTime
      ? largest.slice(0, kept).sort((a, b) => a.first_line - b.first_line)
      : all.slice(0, kept);
  const most = Math.min(shown, all.length);
  const build = (kept: number, cut: boolean): ToolResult => {
    const groups = pick(kept);
    const note =
      groups.length < counted.totalGroups
        ? `Showing ${groups.length} of ${counted.totalGroups} groups${cut ? " to fit size limit" : ""}.`
        : undefined;
    return {
      ...base,
      total_groups: counted.totalGroups,
      ...(counted.otherCount > 0 ? { other_count: counted.otherCount } : {}),
      ...(counted.ungrouped > 0 ? { lines_without_group: counted.ungrouped } : {}),
      ...(note ? { note } : {}),
      groups,
    };
  };
  const whole = build(most, false);
  if (JSON.stringify(whole).length <= limit) return whole;
  let kept = most;
  while (kept > 1 && JSON.stringify(build(kept, true)).length > limit) kept--;
  return fit(build(kept, true), null, limit);
}

const FILTER_KEYS: readonly string[] = ["column", "op", "value"];
const FILTER_KEYS_TEXT = 'A filter\'s keys are "column", "op" and "value".';

/** One filter of an aggregate_table call. A wrong key or op is named, with what to send instead. */
function filterOf(given: unknown, at: number): { column: string; op: FilterOp; value?: string | number } {
  const which = `Filter ${at + 1}`;
  const ops = `The ops are: ${FILTER_OPS.join(", ")}.`;
  if (given === null || typeof given !== "object" || Array.isArray(given)) {
    throw new Error(`${which} is not an object. ${FILTER_KEYS_TEXT}`);
  }
  const filter = given as Record<string, unknown>;
  const present = (key: string) => filter[key] !== undefined && filter[key] !== null;
  const opOf = (value: unknown) => (typeof value === "string" ? filterOpOf(value) : undefined);
  const op = opOf(filter.op);
  const missing = ["column", "op"].filter((key) => !present(key));
  const unknown = Object.keys(filter).filter((key) => !FILTER_KEYS.includes(key));
  // The op a filter means: under "op", or under the one key that is not a filter's.
  const meant = op ?? (!present("op") && unknown.length === 1 ? opOf(filter[unknown[0]!]) : undefined);
  // A key that is not a filter's, while a filter's key is missing, is that key misnamed.
  if (!present("value") && meant !== "empty" && meant !== "not_empty" && unknown.length > 0) missing.push("value");
  if (missing.length > 0 && unknown.length > 0) {
    const named = (keys: string[]) => keys.map((key) => JSON.stringify(key)).join(", ");
    if (missing.length === 1 && unknown.length === 1) {
      const [wrong, right] = [unknown[0]!, missing[0]!];
      const fixed = Object.fromEntries(Object.entries(filter).map(([key, value]) => [key === wrong ? right : key, value]));
      const badOp = right === "op" && (typeof filter[wrong] !== "string" || !filterOpOf(filter[wrong] as string));
      throw new Error(
        `${which} has the key ${JSON.stringify(wrong)} where ${JSON.stringify(right)} belongs. Send it as ${JSON.stringify(fixed)}.${badOp ? ` ${ops}` : ""}`,
      );
    }
    throw new Error(`${which} has the keys ${named(unknown)}, which a filter does not take, and lacks ${named(missing)}. ${FILTER_KEYS_TEXT}`);
  }
  if (!present("column")) throw new Error(`${which} has no "column". ${FILTER_KEYS_TEXT}`);
  if (typeof filter.column !== "string" && typeof filter.column !== "number") {
    throw new Error(`${which}'s "column" must be a column name, as a string.`);
  }
  if (!op) throw new Error(present("op") ? `${which} has the op ${JSON.stringify(filter.op)}. ${ops}` : `${which} has no "op". ${ops}`);
  const value = filter.value;
  return {
    column: String(filter.column),
    op,
    ...(value !== undefined && value !== null ? { value: typeof value === "number" ? value : String(value) } : {}),
  };
}

function aggregateRequest(args: Record<string, unknown>): AggregateRequest {
  const rawFilters =
    args.filters === undefined || args.filters === null
      ? []
      : Array.isArray(args.filters)
        ? args.filters
        : [args.filters];
  const filters = rawFilters.map(filterOf);
  const table =
    typeof args.table === "number" || (typeof args.table === "string" && args.table.trim())
      ? (args.table as string | number)
      : undefined;
  const groupBy = stringList(args.group_by, "group_by");
  const metrics = stringList(args.metrics, "metrics");
  return {
    ...(table !== undefined ? { table } : {}),
    ...(filters.length > 0 ? { filters } : {}),
    ...(groupBy ? { groupBy } : {}),
    ...(metrics ? { metrics } : {}),
    orderBy: args.order_by === "key" ? "key" : "metric",
    limit: integer(args.limit, 50, 1, MAX_SHOWN_GROUPS),
    ...(args.header_rows !== undefined && args.header_rows !== null && args.header_rows !== ""
      ? { headerRows: integer(args.header_rows, 1, 0, 5) }
      : {}),
  };
}

const NOTE_VALUE = 80;
const NOTE_VALUES = 600;

/** A column or a value in a note: in quotes as it is (no escapes, as on the card), on one line. */
const noteQuote = (text: string): string => `"${text.replace(/[\s\u0000-\u001f]+/g, " ").trim()}"`;

/** The note of a result with no rows: for each "=" value that no row has, the column's values that
 *  contain it. A long value is cut, so the note says to match part of a value instead. */
function unmatchedNote(unmatched: NonNullable<AggregateResult["unmatched"]>): string {
  return unmatched
    .map(({ column, value, containing, count }) => {
      const [named, given] = [noteQuote(column), noteQuote(cutText(value, NOTE_VALUE))];
      if (containing.length === 0) return `No row has ${named} = ${given}, and no value of ${named} contains ${given}.`;
      const listed: string[] = [];
      let characters = 0;
      let cut = false;
      for (const text of containing) {
        const shown = cutText(text, NOTE_VALUE);
        if (listed.length > 0 && characters + shown.length > NOTE_VALUES) break;
        cut ||= shown !== text;
        characters += shown.length;
        listed.push(noteQuote(shown));
      }
      const more = count > listed.length ? `, and ${count >= 1_000 ? "at least " : ""}${count - listed.length} more` : "";
      const part = cut ? ` Long values are cut here: op "contains" matches part of a value.` : "";
      return `No row has ${named} = ${given}. Values of ${named} that contain ${given}: ${listed.join(", ")}${more}.${part}`;
    })
    .join(" ");
}

const OVERVIEW_TABLES = 10;

/** A table column in an overview: a column with a range shows no samples, as on the card, and a
 *  column of at most 12 values lists them in place of samples. */
function overviewColumn(column: CsvColumnProfile): Partial<CsvColumnProfile> {
  const { values, ...rest } = column;
  if (column.min !== undefined && column.max !== undefined) {
    const { samples: _samples, ...ranged } = rest;
    return ranged;
  }
  if (!values || values.length > 12) return rest;
  const { samples: _samples, ...listed } = column;
  return listed;
}

export function resolveReadRange(
  startArg: unknown,
  endArg: unknown,
  totalLines: number,
): { start: number; end: number; tailed: boolean } {
  const rawStart = typeof startArg === "number" ? startArg : typeof startArg === "string" ? Number(startArg) : 1;
  const startNum = Number.isFinite(rawStart) ? Math.trunc(rawStart) : 1;
  if (startNum < 0) {
    const tailCount = Math.min(MAX_READ_LINES, Math.max(1, Math.abs(startNum)));
    const start = Math.max(1, totalLines - tailCount + 1);
    const end = endArg !== undefined && endArg !== null && endArg !== ""
      ? Math.min(totalLines, Math.max(start, integer(endArg, totalLines, start, totalLines)))
      : totalLines;
    return { start, end, tailed: true };
  }
  const start = Math.max(1, startNum);
  const end = integer(endArg, start + DEFAULT_READ_LINES - 1, start, start + MAX_READ_LINES - 1);
  return { start, end, tailed: false };
}

export function toolCallKey(name: string, args: Record<string, unknown>): string | undefined {
  const id = typeof args.document_id === "string" && args.document_id ? args.document_id : undefined;
  if (!id) return undefined;
  if (name === TOOL_NAMES.search) {
    if (typeof args.query !== "string" || !args.query.trim()) return undefined;
    const mode = searchMode(args.mode);
    let groupBy: GroupBy | undefined;
    try {
      groupBy = groupByOf(args.group_by);
    } catch {
      return undefined;
    }
    return JSON.stringify([
      name,
      id,
      args.query,
      mode,
      args.from_line ?? 1,
      args.to_line ?? null,
      args.order ?? "first",
      groupBy ?? null,
      flag(args.case_sensitive),
      flag(args.whole_word),
      args.context_lines ?? null,
      args.max_results ?? null,
    ]);
  }
  if (name === TOOL_NAMES.read) {
    return JSON.stringify([name, id, args.start_line ?? 1, args.end_line ?? null]);
  }
  if (name === TOOL_NAMES.aggregate) {
    try {
      return JSON.stringify([name, id, aggregateRequest(args)]);
    } catch {
      return undefined;
    }
  }
  if (name === TOOL_NAMES.overview) return JSON.stringify([name, id]);
  return undefined;
}

export function alreadyShown(
  call: { name: string; args: Record<string, unknown> },
  earlier: { call: { name: string; args: Record<string, unknown> }; result: ToolResult },
): ToolResult | undefined {
  const { result } = earlier;
  if (earlier.call.name !== call.name || earlier.call.args.document_id !== call.args.document_id) return undefined;
  if (
    result.dropped === true ||
    result.already_shown === true ||
    typeof result.error === "string" ||
    result.truncated === true
  ) {
    return undefined;
  }
  if (
    typeof result.note === "string" &&
    (result.note.startsWith("Showing ") || result.note.startsWith("The scan stopped early") || result.note.includes("Passage cut to "))
  ) {
    return undefined;
  }

  const document = typeof result.document === "string" ? { document: result.document } : {};
  if (call.name === TOOL_NAMES.read) {
    const shown = typeof result.lines === "string" ? /^(\d+)-(\d+)$/.exec(result.lines) : null;
    const total = result.total_lines;
    if (!shown || typeof total !== "number") return undefined;
    const [first, last] = [Number(shown[1]), Number(shown[2])];
    const { start, end } = resolveReadRange(call.args.start_line, call.args.end_line, total);
    if (start > total) return undefined;
    const from = Math.min(start, total);
    const to = Math.min(end, total);
    if (from < first || to > last) return undefined;
    return {
      ...document,
      lines: `${from}-${to}`,
      already_shown: true,
      note: `Not re-run: lines ${from}-${to} are already shown in full (lines ${first}-${last}).`,
    };
  }

  const key = toolCallKey(call.name, call.args);
  if (key === undefined || key !== toolCallKey(earlier.call.name, earlier.call.args)) return undefined;
  return {
    ...document,
    already_shown: true,
    note: "Not re-run: this exact call already returned its full result above.",
  };
}

export function failureKind(call: { name: string; args: Record<string, unknown> }): string | undefined {
  return call.name === TOOL_NAMES.search ? `${call.name}|${searchMode(call.args.mode)}` : undefined;
}

export function repeatedFailureHint(call: { name: string; args: Record<string, unknown> }): string {
  return searchMode(call.args.mode) === "regex"
    ? 'Two regex searches in a row failed. Try mode="exact" with a plain string or ID, or mode="keywords".'
    : "This search failed twice in a row. Check arguments or answer from what you have.";
}

export function toolResultSummary(result: ToolResult): string {
  if (typeof result.error === "string") return `failed: ${result.error}`;
  if (typeof result.total_matching_lines === "number") {
    const groups = typeof result.total_groups === "number" ? ` in ${result.total_groups} ${plural(result.total_groups, "group")}` : "";
    return `${result.total_matching_lines.toLocaleString("en-US")} ${plural(result.total_matching_lines, "match")}${groups}`;
  }
  if (Array.isArray(result.passages)) return `${result.passages.length} ${plural(result.passages.length, "passage")}`;
  if (typeof result.rows_matched === "number") {
    const groups = typeof result.total_groups === "number" ? `, ${result.total_groups} ${plural(result.total_groups, "group")}` : "";
    return `${result.rows_matched.toLocaleString("en-US")} ${plural(result.rows_matched, "row")}${groups}`;
  }
  if (typeof result.total_items === "number") return `${result.total_items} ${plural(result.total_items, "item")}`;
  if (typeof result.parts_read === "number") return `${result.parts_read} parts`;
  if (typeof result.lines === "string") return `lines ${result.lines}`;
  if (typeof result.output !== "undefined") return "executed";
  return "ok";
}

export type HarnessToolSet = {
  declarations: ToolDeclaration[];
  has(name: string): boolean;
  execute(
    name: string,
    args: Record<string, unknown>,
    limits?: { maxResultCharacters?: number; maxRequests?: number },
    signal?: AbortSignal,
  ): Promise<ToolResult>;
  describe(name: string, args: Record<string, unknown>): string;
  /** Lets the tools read a text added during the question (a page from the web), kept apart from the
   *  store. */
  addSource(document: StoredDocument): Promise<void>;
  removeSource(id: string): Promise<void>;
};

export function createDocumentTools(options: {
  store: DocumentStore;
  documentIds: string[];
  names?: Record<string, string>;
  budget: Budget;
  generate?: GenerateText;
  hasSearchable?: boolean;
  wholeReads?: boolean;
  hasTables?: boolean;
  maxWholeDocumentReads?: number;
  extraTools?: ExtraToolDefinition[];
  onWholeReadUsage?: (usage: Partial<ModelUsage>) => void;
}): HarnessToolSet {
  const allowed = new Set(options.documentIds);
  const names = new Map<string, string>(Object.entries(options.names ?? {}));
  // Texts added during the question, read from their own store.
  const sources = new MemoryDocumentStore();
  const sourceIds = new Set<string>();
  const storeOf = (id: string): DocumentStore => (sourceIds.has(id) ? sources : options.store);
  const extraMap = new Map<string, ExtraToolDefinition>();
  for (const extra of options.extraTools ?? []) {
    extraMap.set(extra.declaration.name, extra);
  }

  const includeDocTools = options.hasSearchable ?? options.documentIds.length > 0;
  const declarations: ToolDeclaration[] = [
    ...(includeDocTools
      ? [BUILTIN_DECLARATIONS.search, BUILTIN_DECLARATIONS.read, BUILTIN_DECLARATIONS.overview]
      : []),
    ...(options.hasTables ? [BUILTIN_DECLARATIONS.aggregate] : []),
    ...(includeDocTools && options.generate && options.wholeReads !== false
      ? [BUILTIN_DECLARATIONS.analyze]
      : []),
    ...(options.extraTools ?? []).map((e) => e.declaration),
  ];

  const cap = options.budget.toolResultCharacters;
  const maxWholeReads = Math.max(0, Math.trunc(options.maxWholeDocumentReads ?? MAX_WHOLE_DOCUMENT_READS));
  const wholeReadCounts = new Map<string, number>();

  const limitOf = (maxChars?: number): number =>
    typeof maxChars === "number" && Number.isFinite(maxChars)
      ? Math.max(LEAST_RESULT_CHARACTERS, Math.min(cap, Math.trunc(maxChars)))
      : cap;

  async function loadDoc(args: Record<string, unknown>): Promise<StoredDocument> {
    const id = typeof args.document_id === "string" ? args.document_id.trim() : "";
    if (!id) throw new Error("document_id is required.");
    if (!allowed.has(id)) {
      const valid = [...allowed]
        .slice(0, 15)
        .map((k) => `${k}${names.has(k) ? ` (${JSON.stringify(names.get(k))})` : ""}`);
      throw new Error(
        valid.length > 0
          ? `Unknown document_id ${JSON.stringify(id)}. Valid document_ids: ${valid.join(", ")}.`
          : `Unknown document_id ${JSON.stringify(id)}. No files are attached.`,
      );
    }
    const doc = await storeOf(id).get(id);
    if (!doc) throw new Error(`Document ${id} is no longer in the store.`);
    names.set(id, doc.meta.name);
    return withTableProfiles(doc);
  }

  return {
    declarations,
    async addSource(document) {
      await sources.put(document);
      sourceIds.add(document.meta.id);
      allowed.add(document.meta.id);
      names.set(document.meta.id, document.meta.name);
    },
    async removeSource(id) {
      if (!sourceIds.delete(id)) return;
      await sources.delete(id);
      allowed.delete(id);
    },
    has(name: string) {
      return (
        (Object.values(TOOL_NAMES) as string[]).includes(name) || extraMap.has(name)
      );
    },
    describe(name: string, args: Record<string, unknown>) {
      const extra = extraMap.get(name);
      if (extra?.describe) return stepLine(extra.describe(args));
      const id = typeof args.document_id === "string" ? args.document_id : "";
      const file = names.get(id) ?? id;
      switch (name) {
        case TOOL_NAMES.search:
          return stepLine(`Search ${file} (${searchMode(args.mode)}) for ${JSON.stringify(args.query ?? "")}`);
        case TOOL_NAMES.read:
          return stepLine(`Read ${file} L${args.start_line ?? 1}${args.end_line !== undefined ? `-${args.end_line}` : ""}`);
        case TOOL_NAMES.overview:
          return stepLine(`Overview of ${file}`);
        case TOOL_NAMES.aggregate:
          return stepLine(`Aggregate ${file}`);
        case TOOL_NAMES.analyze:
          return stepLine(`Analyze whole ${file}`);
        default:
          return stepLine(`${name}`);
      }
    },
    async execute(name, args, limits = {}, signal) {
      const charLimit = limitOf(limits.maxResultCharacters);
      try {
        const extra = extraMap.get(name);
        if (extra) {
          const res = await extra.execute(args, { signal });
          return wellFormedJson(fitAnswer(res, charLimit));
        }

        if (name === TOOL_NAMES.search) {
          const doc = await loadDoc(args);
          const query = typeof args.query === "string" ? args.query : "";
          if (!query.trim()) throw new Error("query is required.");
          const mode = searchMode(args.mode);
          const groupBy = groupByOf(args.group_by);
          const fromLine = args.from_line !== undefined && args.from_line !== null && args.from_line !== ""
            ? integer(args.from_line, 1, 1, Number.MAX_SAFE_INTEGER)
            : undefined;
          const toLine = args.to_line !== undefined && args.to_line !== null && args.to_line !== ""
            ? integer(args.to_line, doc.meta.lines, 1, Number.MAX_SAFE_INTEGER)
            : undefined;

          if (fromLine !== undefined && fromLine > doc.meta.lines) {
            return {
              document: doc.meta.name,
              error: `from_line ${fromLine} is past the end of ${doc.meta.name} (${doc.meta.lines} lines).`,
            };
          }

          const res = await searchDocument(doc, {
            query,
            mode,
            maxResults:
              mode === "keywords"
                ? integer(args.max_results, 5, 1, 10)
                : groupBy
                  ? integer(args.max_results, DEFAULT_GROUPS, 1, MAX_GROUPS)
                  : integer(args.max_results, DEFAULT_GREP_RESULTS, 1, MAX_GREP_RESULTS),
            contextLines: groupBy ? 0 : integer(args.context_lines, 0, 0, 15),
            caseSensitive: flag(args.case_sensitive),
            wholeWord: flag(args.whole_word),
            fromLine,
            toLine,
            order: args.order === "last" ? "last" : "first",
            groupBy,
            signal,
          });

          if (mode === "keywords") {
            return wellFormedJson(
              fit(
                {
                  document: doc.meta.name,
                  mode,
                  query,
                  passages: res.passages ?? [],
                },
                "passages",
                charLimit,
              ),
            );
          }

          if (groupBy && res.groups) {
            return wellFormedJson(
              groupedResult(
                {
                  document: doc.meta.name,
                  mode,
                  query,
                  group_by: groupBy,
                  total_matching_lines: res.totalMatchingLines ?? 0,
                  ...(res.stoppedEarly ? { stopped_early: true } : {}),
                },
                res.groups,
                integer(args.max_results, DEFAULT_GROUPS, 1, MAX_GROUPS),
                charLimit,
              ),
            );
          }

          const matches: LineMatch[] = res.matches ?? [];
          const base: ToolResult = {
            document: doc.meta.name,
            mode,
            query,
            total_matching_lines: res.totalMatchingLines ?? 0,
            ...(res.stoppedEarly ? { stopped_early: true } : {}),
            ...(res.autoContextBoosted
              ? { auto_context_boosted: true, effective_context_lines: res.effectiveContextLines }
              : {}),
            ...(res.nextFromLine !== undefined ? { next_from_line: res.nextFromLine } : {}),
            ...(res.first ? { first_match: res.first } : {}),
            ...(res.last ? { last_match: res.last } : {}),
            matches,
          };
          return wellFormedJson(fit(base, "matches", charLimit));
        }

        if (name === TOOL_NAMES.read) {
          const doc = await loadDoc(args);
          const total = doc.meta.lines;
          if (total === 0) {
            return { document: doc.meta.name, lines: "0-0", total_lines: 0, content: "" };
          }
          const { start, end, tailed } = resolveReadRange(args.start_line, args.end_line, total);
          if (start > total) {
            return {
              document: doc.meta.name,
              error: `start_line ${start} is past the end of ${doc.meta.name}, which has ${total} ${plural(total, "line")}.`,
              total_lines: total,
            };
          }
          const clampedEnd = Math.min(end, total);
          const rawLines = await storeOf(doc.meta.id).readLines(doc.meta.id, start, clampedEnd);
          const numbered = numberLines(rawLines, start);
          const result: ToolResult = {
            document: doc.meta.name,
            lines: `${start}-${clampedEnd}`,
            total_lines: total,
            ...(tailed ? { tailed: true } : {}),
            content: numbered,
          };
          if (JSON.stringify(result).length <= charLimit) {
            return wellFormedJson(result);
          }
          // Trim trailing lines until it fits charLimit
          let kept = rawLines.length;
          while (kept > 1) {
            const candidate: ToolResult = {
              document: doc.meta.name,
              lines: `${start}-${start + kept - 1}`,
              total_lines: total,
              content: numberLines(rawLines.slice(0, kept), start),
              note: `Showing lines ${start}-${start + kept - 1} to fit size limit. Continue from start_line ${start + kept}.`,
            };
            if (JSON.stringify(candidate).length <= charLimit) return wellFormedJson(candidate);
            kept = Math.max(1, Math.floor(kept * 0.75));
          }
          return wellFormedJson(fitAnswer({ ...result, content: sliceWhole(numbered, Math.max(200, charLimit - 220)) }, charLimit));
        }

        if (name === TOOL_NAMES.overview) {
          const doc = await loadDoc(args);
          const starts = doc.lineStarts ? Uint32Array.from(doc.lineStarts) : undefined;
          const idx = new LineIndex(doc.text, starts);
          const headCount = Math.min(12, idx.lineCount);
          const tailStart = Math.max(headCount + 1, idx.lineCount - 7);
          const fullHead: string[] = [];
          for (let l = 1; l <= headCount; l++) fullHead.push(`${l}| ${sliceWhole(idx.line(l), 140)}`);
          const fullTail: string[] = [];
          for (let l = tailStart; l <= idx.lineCount; l++) fullTail.push(`${l}| ${sliceWhole(idx.line(l), 140)}`);

          const fullOutline = doc.meta.outline.length > 0 ? outlineLines(doc.meta.outline.slice(0, 40)) : [];
          let outlineLimit = fullOutline.length;
          let headLimit = fullHead.length;
          let tailLimit = fullTail.length;
          let issueLimit = doc.meta.logProfile?.topIssues.length ?? 0;
          const tables = doc.meta.tables ?? [];
          const tableCount = doc.meta.tableCount ?? tables.length;
          let colLimit = doc.meta.csvProfile?.columns.length ?? 0;
          let tableLimit = Math.min(OVERVIEW_TABLES, tables.length);
          let tableColumns = tables.reduce((widest, table) => Math.max(widest, table.columns.length), 0);

          const buildOverview = (): ToolResult => {
            const logProfile =
              doc.meta.logProfile && issueLimit >= 0
                ? {
                    ...doc.meta.logProfile,
                    topIssues: doc.meta.logProfile.topIssues.slice(0, issueLimit),
                  }
                : undefined;
            const csvProfile =
              doc.meta.csvProfile && colLimit >= 0
                ? {
                    ...doc.meta.csvProfile,
                    columns: doc.meta.csvProfile.columns.slice(0, colLimit).map(overviewColumn),
                  }
                : undefined;
            const tableProfiles = tables
              .slice(0, tableLimit)
              .map(({ columns, ...table }) => ({
                ...table,
                columnCount: columns.length,
                columns: columns.slice(0, tableColumns).map(overviewColumn),
              }));
            const outline = outlineLimit > 0 ? fullOutline.slice(0, outlineLimit) : undefined;
            const head = fullHead.slice(0, headLimit);
            const tail = tailLimit > 0 ? fullTail.slice(-tailLimit) : [];

            return {
              document: doc.meta.name,
              format: doc.meta.format,
              size: formatBytes(doc.meta.bytes),
              lines: doc.meta.lines,
              estimated_tokens: doc.meta.estimatedTokens,
              ...(outline && outline.length > 0 ? { outline } : {}),
              ...(logProfile ? { log_profile: logProfile } : {}),
              ...(csvProfile ? { csv_profile: csvProfile } : {}),
              ...(tableCount > tableProfiles.length ? { table_count: tableCount } : {}),
              ...(tableProfiles.length > 0 ? { tables: tableProfiles } : {}),
              head,
              ...(tail.length > 0 ? { tail } : {}),
            };
          };

          // A file's tables are on its card: their columns go before its outline is cut to 8, and
          // the list of tables (table_count stays) before head and tail are cut to 2 lines.
          const trimSteps: Array<() => void> = [
            () => { outlineLimit = Math.min(outlineLimit, 15); tableColumns = Math.min(tableColumns, 6); },
            () => { headLimit = Math.min(headLimit, 6); tailLimit = Math.min(tailLimit, 5); },
            () => { tableColumns = 0; },
            () => { outlineLimit = Math.min(outlineLimit, 8); issueLimit = Math.min(issueLimit, 5); colLimit = Math.min(colLimit, 12); },
            () => { headLimit = Math.min(headLimit, 3); tailLimit = Math.min(tailLimit, 2); tableLimit = Math.min(tableLimit, 3); },
            () => { outlineLimit = 0; issueLimit = Math.min(issueLimit, 3); colLimit = Math.min(colLimit, 6); tableLimit = 0; },
            () => { headLimit = Math.min(headLimit, 2); tailLimit = Math.min(tailLimit, 2); issueLimit = 0; colLimit = 0; },
          ];

          let candidate = buildOverview();
          for (const step of trimSteps) {
            if (JSON.stringify(candidate).length <= charLimit) break;
            step();
            candidate = buildOverview();
          }
          return wellFormedJson(fit(candidate, "outline", charLimit));
        }

        if (name === TOOL_NAMES.aggregate) {
          const doc = await loadDoc(args);
          const req = aggregateRequest(args);
          const agg = await aggregateTable(doc, req, signal);
          const result: ToolResult = {
            document: doc.meta.name,
            table: agg.table,
            columns: agg.columns,
            header_line: agg.headerLine,
            rows_read: agg.rowsRead,
            rows_matched: agg.rowsMatched,
            ...(agg.compared ? { compared: agg.compared } : {}),
            total_groups: agg.totalGroups,
            groups: agg.groups,
            ...(agg.otherRows > 0 ? { other_rows: agg.otherRows } : {}),
            ...(Object.keys(agg.notNumbers).length > 0 ? { non_numeric_skipped: agg.notNumbers } : {}),
            ...(agg.unmatched ? { note: unmatchedNote(agg.unmatched) } : {}),
          };
          return wellFormedJson(fit(result, "groups", charLimit));
        }

        if (name === TOOL_NAMES.analyze) {
          if (!options.generate) {
            return { error: "analyze_whole_document is unavailable: model adapter does not implement generateText." };
          }
          const doc = await loadDoc(args);
          const task = typeof args.task === "string" ? args.task.trim() : "";
          if (!task) throw new Error("task is required.");
          const used = wholeReadCounts.get(doc.meta.id) ?? 0;
          if (used >= maxWholeReads) {
            return {
              document: doc.meta.name,
              error: `Whole-document read limit (${maxWholeReads}) reached for ${doc.meta.name}. Use search_document or read_document.`,
            };
          }
          wholeReadCounts.set(doc.meta.id, used + 1);

          const output = args.output === "items" ? "items" : "answer";
          const labels = stringList(args.labels, "labels")?.map((l) => l.trim()).filter(Boolean);
          if (labels && (labels.length > MAX_ITEM_LABELS || labels.some((l) => l.length > MAX_LABEL_CHARACTERS))) {
            throw new Error(`labels takes up to ${MAX_ITEM_LABELS} labels, each <= ${MAX_LABEL_CHARACTERS} chars.`);
          }

          let linesMatching: FilterMatchingOptions | undefined;
          if (args.lines_matching && typeof args.lines_matching === "object") {
            const lm = args.lines_matching as { query?: unknown; mode?: unknown; context_lines?: unknown };
            if (typeof lm.query === "string" && lm.query.trim()) {
              linesMatching = {
                query: lm.query.trim(),
                mode: lm.mode === "regex" || lm.mode === "keywords" ? lm.mode : "exact",
                context_lines:
                  typeof lm.context_lines === "number" ? Math.max(0, Math.min(15, lm.context_lines)) : 2,
              };
            }
          }

          const res = await analyzeWholeDocument({
            document: doc,
            task,
            generate: options.generate,
            budget: options.budget,
            output,
            labels,
            linesMatching,
            maxRequests: limits.maxRequests,
            signal,
            onUsage: options.onWholeReadUsage,
          });

          if ("items" in res) {
            const itemsRes = res as WholeItemsResult;
            return wellFormedJson(
              fitAnswer(
                {
                  document: doc.meta.name,
                  total_items: itemsRes.items.length,
                  ...(Object.keys(itemsRes.countsByLabel).length > 0 ? { counts_by_label: itemsRes.countsByLabel } : {}),
                  items: itemsRes.items.slice(0, 50),
                  unverified_items: itemsRes.unverified,
                  parts_read: itemsRes.parts,
                  ...(itemsRes.linesConsidered !== undefined ? { lines_considered: itemsRes.linesConsidered } : {}),
                },
                Math.max(charLimit, 12_000),
              ),
            );
          }

          const ansRes = res as WholeDocumentResult;
          return wellFormedJson(
            fitAnswer(
              {
                document: doc.meta.name,
                answer: ansRes.answer,
                parts_read: ansRes.parts,
                relevant_parts: ansRes.relevantParts,
                ...(ansRes.linesConsidered !== undefined ? { lines_considered: ansRes.linesConsidered } : {}),
                ...(ansRes.failedParts > 0 ? { failed_parts: ansRes.failedParts } : {}),
              },
              Math.max(charLimit, 12_000),
            ),
          );
        }

        return { error: `Unknown tool: ${name}` };
      } catch (err) {
        // The full message is for the model (a wrong column name gets the table's columns).
        return { error: err instanceof Error ? err.message : String(err) };
      }
    },
  };
}

