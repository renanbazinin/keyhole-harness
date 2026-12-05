import { estimateTokens } from "./tokens.js";
import { sliceWhole } from "./text-utils.js";
import { TOOL_NAMES } from "./tools.js";
import type { Evidence, ModelMessage, ModelToolRound, NumberRange, ToolCall, ToolResult } from "./types.js";

function rangeOf(value: unknown): NumberRange | undefined {
  if (typeof value === "number" && Number.isFinite(value)) return [value, value];
  if (typeof value !== "string") return undefined;
  const match = /^(\d+)(?:-(\d+))?$/.exec(value.trim());
  if (!match) return undefined;
  const from = Number(match[1]);
  const to = match[2] === undefined ? from : Number(match[2]);
  return to >= from ? [from, to] : undefined;
}

/** Merges overlapping or adjacent 1-based line ranges into sorted disjoint intervals. */
export function mergeRanges(ranges: readonly NumberRange[]): NumberRange[] {
  const sorted = [...ranges].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const merged: NumberRange[] = [];
  for (const [from, to] of sorted) {
    const last = merged.at(-1);
    if (last && from <= last[1] + 1) last[1] = Math.max(last[1], to);
    else merged.push([from, to]);
  }
  return merged;
}

const defined = <T>(values: Array<T | undefined>): T[] =>
  values.filter((value): value is T => value !== undefined);

/** Extracts grounded line/file evidence from a tool call and its result. */
export function evidenceOf(call: ToolCall, result: ToolResult): Evidence | undefined {
  const documentId = call.args.document_id;
  if (typeof documentId !== "string" || !documentId || typeof result.error === "string" || result.dropped === true) {
    return undefined;
  }
  const entry: Evidence = {
    tool: call.name,
    documentId,
    ...(typeof result.document === "string" ? { document: result.document } : {}),
    ...(call.id ? { callId: call.id } : {}),
  };

  const withRanges = (lines: NumberRange[]): Evidence => ({
    ...entry,
    ...(lines.length > 0 ? { lines: mergeRanges(lines) } : {}),
  });

  switch (call.name) {
    case TOOL_NAMES.read:
      return withRanges(defined([rangeOf(result.lines)]));
    case TOOL_NAMES.search: {
      const query = typeof call.args.query === "string" ? { query: call.args.query } : {};
      const mode = typeof result.mode === "string" ? { mode: result.mode } : {};
      if (Array.isArray(result.passages)) {
        const passages = result.passages as Array<{ from?: unknown; to?: unknown; lines?: unknown }>;
        const ranges = defined(
          passages.map((p): NumberRange | undefined => {
            if (typeof p.from === "number" && typeof p.to === "number") return [p.from, p.to];
            return rangeOf(p.lines);
          }),
        );
        return { ...withRanges(ranges), ...query, ...mode };
      }
      const matches = (Array.isArray(result.matches) ? result.matches : []) as Array<{
        line?: unknown;
        before?: unknown;
        after?: unknown;
      }>;
      const count = (v: unknown) => (Array.isArray(v) ? v.length : 0);
      const lines = defined(
        matches.map((m): NumberRange | undefined =>
          typeof m.line === "number"
            ? [Math.max(1, m.line - count(m.before)), m.line + count(m.after)]
            : undefined,
        ),
      );
      return {
        ...withRanges(lines),
        ...query,
        ...mode,
        ...(typeof result.total_matching_lines === "number"
          ? { totalMatchingLines: result.total_matching_lines }
          : {}),
      };
    }
    case TOOL_NAMES.overview: {
      const total = typeof result.lines === "number" ? result.lines : 0;
      if (total < 1) return entry;
      return withRanges(
        total > 40 ? [[1, 25], [Math.max(1, total - 14), total]] : [[1, total]],
      );
    }
    case TOOL_NAMES.analyze: {
      const items = (Array.isArray(result.items) ? result.items : []) as Array<{ line?: unknown }>;
      const lines = items.flatMap((item): NumberRange[] =>
        typeof item.line === "number" && Number.isInteger(item.line) && item.line > 0
          ? [[item.line, item.line]]
          : [],
      );
      return {
        ...withRanges(lines),
        whole: true,
        ...(typeof call.args.task === "string" ? { query: call.args.task } : {}),
      };
    }
    case TOOL_NAMES.aggregate: {
      const groups = (Array.isArray(result.groups) ? result.groups : []) as Array<{ lines?: unknown }>;
      const lines = groups.flatMap((g) =>
        Array.isArray(g.lines) ? g.lines.filter((l): l is number => typeof l === "number") : [],
      );
      const header =
        typeof result.header_line === "number" && result.header_line > 0 ? [result.header_line] : [];
      return withRanges([...header, ...lines].map((l): NumberRange => [l, l]));
    }
    default:
      return entry;
  }
}

const SMALL_RESULT_CHARACTERS = 450;
const KEPT_ANSWER_CHARACTERS = 2_400;
const MOST_RANGES = 40;
const KEPT_GROUPS = 20;
const KEPT_ITEMS = 15;

const rangeText = ([from, to]: NumberRange) => (to > from ? `${from}-${to}` : String(from));

/**
 * Deterministic stand-in masking (never LLM summaries).
 * Replaces large tool results with compact structured pointers preserving line ranges and totals.
 */
export function stubResult(call: ToolCall, result: ToolResult): ToolResult | undefined {
  if (typeof result.error === "string" || result.dropped === true) return undefined;
  const serialized = JSON.stringify(result);
  if (serialized.length < SMALL_RESULT_CHARACTERS) return undefined;

  const evidence = evidenceOf(call, result);
  const base: ToolResult = {
    ...(typeof result.document === "string" ? { document: result.document } : {}),
    dropped: true,
  };
  const lines = evidence?.lines?.slice(0, MOST_RANGES).map(rangeText);

  let stub: ToolResult;
  switch (call.name) {
    case TOOL_NAMES.read:
      stub = {
        ...base,
        ...(typeof result.lines === "string" ? { lines: result.lines } : {}),
        ...(typeof result.total_lines === "number" ? { total_lines: result.total_lines } : {}),
        note: "Masked stand-in: lines were shown earlier. Re-read with read_document if needed.",
      };
      break;
    case TOOL_NAMES.search:
      stub = {
        ...base,
        ...(typeof result.mode === "string" ? { mode: result.mode } : {}),
        ...(typeof call.args.query === "string" ? { query: sliceWhole(call.args.query, 160) } : {}),
        ...(typeof result.total_matching_lines === "number"
          ? { total_matching_lines: result.total_matching_lines }
          : {}),
        ...(lines && lines.length > 0 ? { lines_shown: lines } : {}),
        ...(typeof result.group_by === "string" ? { group_by: result.group_by } : {}),
        ...(typeof result.total_groups === "number" ? { total_groups: result.total_groups } : {}),
        ...(Array.isArray(result.groups) ? { groups: result.groups.slice(0, KEPT_GROUPS) } : {}),
        note: "Masked stand-in: search results shown earlier. Use read_document on listed lines if needed.",
      };
      break;
    case TOOL_NAMES.aggregate:
      stub = {
        ...base,
        ...(typeof result.table === "string" ? { table: result.table } : {}),
        ...(typeof result.rows_matched === "number" ? { rows_matched: result.rows_matched } : {}),
        ...(typeof result.total_groups === "number" ? { total_groups: result.total_groups } : {}),
        ...(Array.isArray(result.groups) ? { groups: result.groups.slice(0, KEPT_GROUPS) } : {}),
        note: "Masked stand-in: top aggregated groups preserved.",
      };
      break;
    case TOOL_NAMES.analyze:
      if (typeof result.total_items === "number") {
        stub = {
          ...base,
          total_items: result.total_items,
          ...(result.counts_by_label ? { counts_by_label: result.counts_by_label } : {}),
          ...(Array.isArray(result.items) ? { items: result.items.slice(0, KEPT_ITEMS) } : {}),
          note: "Masked stand-in: item counts and first items preserved.",
        };
      } else {
        const answer = typeof result.answer === "string" ? result.answer : "";
        stub = {
          ...base,
          ...(typeof result.parts_read === "number" ? { parts_read: result.parts_read } : {}),
          answer: answer.length > KEPT_ANSWER_CHARACTERS ? `${sliceWhole(answer, KEPT_ANSWER_CHARACTERS)}…` : answer,
          note: "Masked stand-in: start of whole-file analysis preserved.",
        };
      }
      break;
    case TOOL_NAMES.overview:
      stub = {
        ...base,
        note: "Masked stand-in: overview shown earlier. Re-call get_document_overview if needed.",
      };
      break;
    default:
      stub = {
        ...base,
        note: "Masked stand-in: tool result omitted to save context tokens.",
      };
      break;
  }

  return JSON.stringify(stub).length < serialized.length ? stub : undefined;
}

/**
 * Replaces tool results in rounds older than the latest `keepFullRounds` (default 2)
 * with deterministic stand-in pointers. Never mutates the original array or round objects.
 */
export function maskToolRounds(
  messages: readonly ModelMessage[],
  keepFullRounds = 2,
): {
  messages: ModelMessage[];
  roundsMasked: number;
  tokensFreed: number;
  maskedRoundIndices: Set<number>;
} {
  const roundIndices: number[] = [];
  for (let i = 0; i < messages.length; i++) {
    if (messages[i]!.role === "tools") roundIndices.push(i);
  }

  const keep = Math.max(0, Math.trunc(keepFullRounds));
  const cutoff = Math.max(0, roundIndices.length - keep);
  const indicesToMask = new Set(roundIndices.slice(0, cutoff));

  if (indicesToMask.size === 0) {
    return {
      messages: [...messages],
      roundsMasked: 0,
      tokensFreed: 0,
      maskedRoundIndices: new Set(),
    };
  }

  let roundsMasked = 0;
  let tokensFreed = 0;
  const maskedRoundIndices = new Set<number>();

  const out = messages.map((msg, idx): ModelMessage => {
    if (!indicesToMask.has(idx) || msg.role !== "tools") return msg;
    const round = msg as ModelToolRound;
    let changed = false;
    let savedThisRound = 0;

    const newAnswers = round.answers.map((ans) => {
      const stub = stubResult(ans.call, ans.result);
      if (!stub) return ans;
      const beforeTok = estimateTokens(JSON.stringify(ans.result));
      const afterTok = estimateTokens(JSON.stringify(stub));
      if (afterTok >= beforeTok) return ans;
      changed = true;
      savedThisRound += beforeTok - afterTok;
      return { call: ans.call, result: stub };
    });

    if (!changed) return msg;
    roundsMasked++;
    tokensFreed += savedThisRound;
    maskedRoundIndices.add(idx);
    // Drop `raw` so provider-formatted messages are rebuilt with masked answers
    return { role: "tools", calls: round.calls, answers: newAnswers };
  });

  return { messages: out, roundsMasked, tokensFreed, maskedRoundIndices };
}
