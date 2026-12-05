import { logTemplate, timeKey } from "./analyze.js";
import { composed, foldCase, LineIndex, sliceWhole } from "../core/text-utils.js";
import type { StoredDocument } from "./types.js";

export type GroupBy = "capture" | "minute" | "hour" | "day" | "shape";
export const GROUP_BY_VALUES: readonly GroupBy[] = ["capture", "minute", "hour", "day", "shape"];

export type GroupCount = {
  key: string;
  count: number;
  firstLine: number;
  lastLine: number;
};

export type GroupResult = {
  groups: GroupCount[];
  totalGroups: number;
  otherCount: number;
  ungrouped: number;
};

export const MAX_GROUP_KEYS = 10_000;
const MAX_KEY_CHARACTERS = 120;

export class GroupCounter {
  private readonly groups = new Map<string, GroupCount>();
  private otherCount = 0;
  private ungrouped = 0;

  constructor(readonly by: GroupBy) {}

  add(line: number, text: string, capture?: string): void {
    this.addKey(line, this.keyOf(text, capture));
  }

  addKey(line: number, key: string | undefined): void {
    if (key === undefined) {
      this.ungrouped++;
      return;
    }
    const existing = this.groups.get(key);
    if (existing) {
      existing.count++;
      existing.lastLine = line;
    } else if (this.groups.size < MAX_GROUP_KEYS) {
      this.groups.set(key, { key, count: 1, firstLine: line, lastLine: line });
    } else {
      this.otherCount++;
    }
  }

  keyOf(text: string, capture: string | undefined): string | undefined {
    if (this.by === "capture") {
      return capture === undefined ? undefined : sliceWhole(capture, MAX_KEY_CHARACTERS);
    }
    if (this.by === "shape") {
      return sliceWhole(logTemplate(text), MAX_KEY_CHARACTERS) || undefined;
    }
    return timeKey(text, this.by);
  }

  result(): GroupResult {
    const byTime = this.by === "minute" || this.by === "hour" || this.by === "day";
    const groups = [...this.groups.values()].sort(
      byTime
        ? (a, b) => a.firstLine - b.firstLine
        : (a, b) => b.count - a.count || a.firstLine - b.firstLine,
    );
    return {
      groups,
      totalGroups: this.groups.size,
      otherCount: this.otherCount,
      ungrouped: this.ungrouped,
    };
  }
}

// --- Regex safety & Unicode-aware word boundaries (zero node:vm) ---

const NESTED_QUANTIFIER = /\(((?:[^()\\]|\\.)*[+*}](?:[^()\\]|\\.)*)\)\s*[+*{]/g;
const REGEX_ATOM = /\\[pPu]\{[^}]*\}|\\x[0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4}|\\.|\[(?:[^\]\\]|\\.)*\]|\{\d*,?\d*\}|[\s\S]/gu;
const CLASS_ESCAPE = /^\\[dDwWsSbBpP]/;
const QUANTIFIER = /^(?:[+*?]|\{\d*,?\d*\})$/;

function separatedRepeat(body: string): boolean {
  const atoms: string[] = body.match(REGEX_ATOM) ?? [];
  if (atoms.includes("|")) return false;
  const last = atoms.at(-1);
  if (last === undefined) return false;
  let separator: string;
  if (last.startsWith("\\")) {
    if (last.length !== 2 || CLASS_ESCAPE.test(last) || /^\\[0-9ck]$/.test(last)) return false;
    separator = last[1]!;
  } else {
    if (last.length !== 1 || ".?*+{}()[]|^$".includes(last)) return false;
    separator = last;
  }
  for (let index = 0; index < atoms.length - 1; index++) {
    const next = atoms[index + 1]!;
    if (!QUANTIFIER.test(next) || QUANTIFIER.test(atoms[index]!)) continue;
    try {
      if (new RegExp(`^(?:${atoms[index]})$`, "iu").test(separator)) return false;
    } catch {
      return false;
    }
  }
  return true;
}

function hasUnicodeEscape(pattern: string): boolean {
  for (let at = pattern.indexOf("\\"); at !== -1 && at + 2 < pattern.length; at = pattern.indexOf("\\", at + 2)) {
    const next = pattern[at + 1]!;
    if ((next === "p" || next === "P" || next === "u") && pattern[at + 2] === "{") return true;
  }
  return false;
}

const WORD_CLASS = "\\p{L}\\p{M}\\p{N}_";
const SYMBOL_MARKS = "\\uFE00-\\uFE0F\\u{E0100}-\\u{E01EF}\\p{Me}";
const WORD_PATTERN = `(?:(?![${SYMBOL_MARKS}])[${WORD_CLASS}])`;
const NOT_WORD_PATTERN = `(?:[${SYMBOL_MARKS}]|[^${WORD_CLASS}])`;

export function unicodeWordPattern(pattern: string, exact = true): string | undefined {
  let out = "";
  let inClass = false;
  for (let at = 0; at < pattern.length; at++) {
    const character = pattern[at]!;
    if (character === "\\") {
      const next = pattern[at + 1];
      if (next === undefined) return undefined;
      at++;
      if (inClass) {
        if (next === "w") out += WORD_CLASS;
        else if (next === "W") return undefined;
        else out += `\\${next}`;
      } else if (next === "w") {
        out += exact ? WORD_PATTERN : `[${WORD_CLASS}]`;
      } else if (next === "W") {
        out += exact ? NOT_WORD_PATTERN : "[^\\p{L}\\p{N}_]";
      } else if (next === "b" && exact) {
        out += `(?:(?<=${WORD_PATTERN})(?!${WORD_PATTERN})|(?<!${WORD_PATTERN})(?=${WORD_PATTERN}))`;
      } else if (next === "B" && exact) {
        out += `(?:(?<=${WORD_PATTERN})(?=${WORD_PATTERN})|(?<!${WORD_PATTERN})(?!${WORD_PATTERN}))`;
      } else {
        out += `\\${next}`;
      }
      continue;
    }
    if (character === "[" && !inClass) inClass = true;
    else if (character === "]" && inClass) inClass = false;
    out += character;
  }
  return out;
}

export function unsafeRegexReason(given: string): string | null {
  if (given.length > 300) return "Regex is longer than 300 characters.";
  const pattern = composed(given);
  for (const [, body] of pattern.matchAll(NESTED_QUANTIFIER)) {
    if (!separatedRepeat(unicodeWordPattern(body!, false) ?? body!)) {
      return "Regex has a nested quantifier like (a+)+, which can hang on large files. Simplify it.";
    }
  }
  try {
    new RegExp(pattern);
    if (hasUnicodeEscape(pattern)) new RegExp(pattern, "u");
  } catch (error) {
    return `Invalid regex: ${error instanceof Error ? error.message : String(error)}`;
  }
  return null;
}

function compileRegex(given: string, flags: string): RegExp {
  const pattern = composed(given);
  const unicode = unicodeWordPattern(pattern);
  if (unicode !== undefined) {
    try {
      return new RegExp(unicode, `${flags}u`);
    } catch {
      // fallback
    }
  }
  try {
    return new RegExp(pattern, `${flags}u`);
  } catch {
    return new RegExp(pattern, flags);
  }
}

// --- Exact & Regex Line Search ---

export const REGEX_TIME_LIMIT_MS = 3_000;
const MAX_REGEX_STEPS = 250_000;
const SHOWN_LINE_CHARACTERS = 400;
const AUTO_CONTEXT_SINGLE = 15;
const AUTO_CONTEXT_FEW = 10;

const WORD_CHARACTER = new RegExp(`^${WORD_PATTERN}`, "u");

function wordBefore(text: string, at: number): boolean {
  if (at <= 0) return false;
  const low = text.charCodeAt(at - 1);
  const from = low >= 0xdc00 && low <= 0xdfff && at >= 2 ? at - 2 : at - 1;
  return WORD_CHARACTER.test(text.slice(from, at));
}

function wordAt(text: string, at: number): boolean {
  if (at >= text.length) return false;
  return WORD_CHARACTER.test(String.fromCodePoint(text.codePointAt(at)!));
}

function clip(line: string, column: number): string {
  if (line.length <= SHOWN_LINE_CHARACTERS) return line;
  let start = Math.max(0, Math.min(column - SHOWN_LINE_CHARACTERS / 2, line.length - SHOWN_LINE_CHARACTERS));
  const code = line.charCodeAt(start);
  if (start > 0 && code >= 0xdc00 && code <= 0xdfff) start++;
  const end = start + SHOWN_LINE_CHARACTERS;
  return `${start > 0 ? "…" : ""}${sliceWhole(line, end).slice(start)}${end < line.length ? "…" : ""}`;
}

export type LineMatch = {
  line: number;
  text: string;
  before?: string[];
  after?: string[];
};

export type RankedPassage = {
  from: number;
  to: number;
  score: number;
  text: string;
};

export type SearchDocumentOptions = {
  query: string;
  mode?: "keywords" | "exact" | "regex";
  maxResults?: number;
  contextLines?: number;
  caseSensitive?: boolean;
  wholeWord?: boolean;
  fromLine?: number;
  toLine?: number;
  order?: "first" | "last";
  groupBy?: GroupBy;
  timeLimitMs?: number;
  signal?: AbortSignal;
};

export type SearchDocumentResult = {
  mode: "keywords" | "exact" | "regex";
  query: string;
  totalMatchingLines?: number;
  stoppedEarly?: boolean;
  matches?: LineMatch[];
  last?: LineMatch;
  first?: LineMatch;
  nextFromLine?: number;
  effectiveContextLines?: number;
  autoContextBoosted?: boolean;
  groups?: GroupResult;
  passages?: RankedPassage[];
};

function buildMatchEntry(
  index: LineIndex,
  line: number,
  column: number,
  context: number,
): LineMatch {
  const match: LineMatch = { line, text: clip(index.line(line), column) };
  if (context > 0) {
    match.before = [];
    match.after = [];
    for (let other = Math.max(1, line - context); other < line; other++) {
      match.before.push(`${other}| ${clip(index.line(other), 0)}`);
    }
    for (let other = line + 1; other <= Math.min(index.lineCount, line + context); other++) {
      match.after.push(`${other}| ${clip(index.line(other), 0)}`);
    }
  }
  return match;
}

// --- BM25 Keyword Search ---

const PASSAGE_CHARACTERS = 1_500;
const PASSAGE_MAX_LINES = 40;
const MAX_OCCURRENCES_PER_TERM = 200_000;
const MAX_TERMS = 12;

const STOPWORDS = new Set([
  "the", "and", "for", "are", "was", "with", "that", "this", "what", "how", "why", "when", "where", "who",
  "from", "into", "about", "does", "did", "have", "has", "had", "you", "your", "can", "all", "any", "not",
  "של", "את", "על", "עם", "מה", "איך", "למה", "מתי", "איפה", "מי", "זה", "זאת", "גם", "או", "אם", "כל", "יש", "אין",
]);

const HEBREW_POINT = "\\u0591-\\u05bd\\u05bf\\u05c1\\u05c2\\u05c4\\u05c5\\u05c7\\u034f";
const HEBREW_LETTER = "\\u05d0-\\u05ea";
const QUERY_SPLIT = new RegExp(
  `(?:(?!['"])[^\\p{L}\\p{M}\\p{N}_])+|(?<![${HEBREW_LETTER}][${HEBREW_POINT}]*)['"]|['"](?![${HEBREW_LETTER}])`,
  "u",
);
const DOUBLE_GERESH = new RegExp(`(?<=[${HEBREW_LETTER}][${HEBREW_POINT}]*)''(?=[${HEBREW_LETTER}])`, "gu");
const WITHOUT_SPACES = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}]/u;
const IDEOGRAPHS = /^[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]+$/u;
const HEBREW_WORD = new RegExp(`^[${HEBREW_LETTER}${HEBREW_POINT}'"]+$`, "u");
const HEBREW_POINTS = new RegExp(`[${HEBREW_POINT}]`, "gu");
const HEBREW_PREFIXES = "והבכלמש";
const HEBREW_FINALS: Record<string, string> = { "ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ" };

let wordSegmenter: Intl.Segmenter | undefined | null;
function segmentWords(run: string): string[] {
  if (wordSegmenter === undefined) {
    try {
      wordSegmenter = new Intl.Segmenter("und", { granularity: "word" });
    } catch {
      wordSegmenter = null;
    }
  }
  if (!wordSegmenter) return [run];
  const words: string[] = [];
  for (const piece of wordSegmenter.segment(run)) if (piece.isWordLike) words.push(piece.segment);
  return words.length > 0 ? words : [run];
}

function hebrewVariants(word: string): string[] {
  const final = HEBREW_FINALS[word.at(-1)!];
  return final ? [word, word.slice(0, -1) + final] : [word];
}

export function searchTerms(query: string): Array<{ term: string; variants: string[]; hebrew?: true }> {
  const terms = new Map<string, { term: string; variants: string[]; hebrew?: true }>();
  for (const word of foldCase(composed(query)).replace(DOUBLE_GERESH, "\"").split(QUERY_SPLIT)) {
    for (const piece of WITHOUT_SPACES.test(word) ? segmentWords(word) : [word]) {
      const cpLen = [...piece].length;
      if (!piece || STOPWORDS.has(piece) || cpLen < (IDEOGRAPHS.test(piece) ? 1 : 2)) continue;
      if (!HEBREW_WORD.test(piece)) {
        if (!terms.has(piece)) terms.set(piece, { term: piece, variants: [piece] });
        continue;
      }
      const bare = piece.replace(HEBREW_POINTS, "");
      if (bare.length < 2 || STOPWORDS.has(bare)) continue;
      if (!terms.has(bare)) terms.set(bare, { term: bare, variants: hebrewVariants(bare), hebrew: true });
      let stem = bare;
      for (let s = 1; s <= 3 && stem.length > 3 && HEBREW_PREFIXES.includes(stem[0]!) && !"'\"".includes(stem[1]!); s++) {
        stem = stem.slice(1);
        if (!terms.has(stem)) terms.set(stem, { term: stem, variants: hebrewVariants(stem), hebrew: true });
      }
    }
  }
  return [...terms.values()].slice(0, MAX_TERMS);
}

function buildPassages(index: LineIndex): Array<{ from: number; to: number }> {
  const passages: Array<{ from: number; to: number }> = [];
  let line = 1;
  while (line <= index.lineCount) {
    const from = line;
    let chars = 0;
    let count = 0;
    while (line <= index.lineCount && count < PASSAGE_MAX_LINES && chars < PASSAGE_CHARACTERS) {
      chars += index.endOf(line) - index.startOf(line) + 1;
      count++;
      line++;
    }
    passages.push({ from, to: line - 1 });
  }
  return passages;
}

function rankKeywords(
  doc: StoredDocument,
  index: LineIndex,
  query: string,
  topK: number,
  fromLine: number,
  toLine: number,
): RankedPassage[] {
  const terms = searchTerms(query);
  if (terms.length === 0 || index.lineCount === 0) return [];

  const passages = buildPassages(index);
  const passageCount = passages.length;
  const averageLength = Math.max(1, doc.text.length / passageCount);
  const lowerText = foldCase(doc.text);

  const termFreqs = terms.map((entry) => {
    const freq = new Map<number, number>();
    let seen = 0;
    for (const variant of entry.variants) {
      let at = lowerText.indexOf(variant);
      while (at !== -1 && seen < MAX_OCCURRENCES_PER_TERM) {
        seen++;
        const line = index.lineAt(at);
        if (line >= fromLine && line <= toLine) {
          // binary search passage
          let lo = 0;
          let hi = passages.length - 1;
          while (lo < hi) {
            const mid = (lo + hi + 1) >> 1;
            if (passages[mid]!.from <= line) lo = mid;
            else hi = mid - 1;
          }
          freq.set(lo, (freq.get(lo) ?? 0) + 1);
        }
        at = lowerText.indexOf(variant, at + variant.length);
      }
    }
    return { entry, freq, seen };
  });

  const scores = new Map<number, number>();
  for (const { freq } of termFreqs) {
    const df = freq.size;
    if (df === 0) continue;
    const idf = Math.log(1 + (passageCount - df + 0.5) / (df + 0.5));
    for (const [pIdx, tf] of freq) {
      const p = passages[pIdx]!;
      const pLen = Math.max(1, index.endOf(p.to) - index.startOf(p.from) + 1);
      const bm25 = (idf * (tf * 2.2)) / (tf + 1.2 * (0.25 + 0.75 * (pLen / averageLength)));
      scores.set(pIdx, (scores.get(pIdx) ?? 0) + bm25);
    }
  }

  // Phrase boost
  const phrase = foldCase(composed(query.trim()));
  if (terms.length > 1 && phrase.length <= 200) {
    let at = lowerText.indexOf(phrase);
    let hits = 0;
    while (at !== -1 && hits < 500) {
      hits++;
      const line = index.lineAt(at);
      if (line >= fromLine && line <= toLine) {
        let lo = 0;
        let hi = passages.length - 1;
        while (lo < hi) {
          const mid = (lo + hi + 1) >> 1;
          if (passages[mid]!.from <= line) lo = mid;
          else hi = mid - 1;
        }
        scores.set(lo, (scores.get(lo) ?? 0) * 1.5 + 1);
      }
      at = lowerText.indexOf(phrase, at + phrase.length);
    }
  }

  const ranked = [...scores.entries()]
    .filter(([pIdx]) => {
      const p = passages[pIdx]!;
      return p.to >= fromLine && p.from <= toLine;
    })
    .sort((a, b) => b[1] - a[1] || a[0] - b[0])
    .slice(0, topK);

  return ranked.map(([pIdx, score]) => {
    const p = passages[pIdx]!;
    const lines: string[] = [];
    for (let l = p.from; l <= p.to; l++) lines.push(`${l}| ${index.line(l)}`);
    return {
      from: p.from,
      to: p.to,
      score: Math.round(score * 100) / 100,
      text: lines.join("\n"),
    };
  });
}

/**
 * Searches a `StoredDocument` in `keywords` (BM25), `exact`, or `regex` mode.
 * Browser-native (zero `node:vm`), with per-search step/time guard, Unicode-aware `wholeWord`,
 * `fromLine`/`toLine`, `order: "first"|"last"`, `nextFromLine` paging cursor,
 * automatic context boost (up to 15 lines when 1-3 matches are found), and `groupBy`.
 */
export async function searchDocument(
  document: StoredDocument,
  options: SearchDocumentOptions,
): Promise<SearchDocumentResult> {
  options.signal?.throwIfAborted();
  const query = options.query;
  if (!query) throw new Error("The search query is empty.");

  const mode = options.mode ?? "keywords";
  const starts = document.lineStarts ? Uint32Array.from(document.lineStarts) : undefined;
  const index = new LineIndex(document.text, starts);
  const fromLine = Math.max(1, Math.trunc(options.fromLine ?? 1));
  const toLine = Math.min(index.lineCount, Math.trunc(options.toLine ?? index.lineCount));

  if (mode === "keywords") {
    const maxResults = Math.max(1, Math.min(10, Math.trunc(options.maxResults ?? 5)));
    const passages =
      toLine < fromLine ? [] : rankKeywords(document, index, query, maxResults, fromLine, toLine);
    return { mode, query, passages };
  }

  if (options.groupBy === "capture" && mode !== "regex") {
    throw new Error('group_by "capture" requires mode "regex" with a capture group, e.g. PAY-(\\d+).');
  }

  let pattern: RegExp | undefined;
  let needle = "";
  let wordStart = false;
  let wordEnd = false;
  const caseSensitive = options.caseSensitive === true;
  const wholeWord = mode === "exact" && options.wholeWord === true;

  if (mode === "regex") {
    const problem = unsafeRegexReason(query);
    if (problem) throw new Error(problem);
    pattern = compileRegex(query, caseSensitive ? "" : "i");
  } else {
    const comp = composed(query);
    needle = caseSensitive ? comp : foldCase(comp);
    if (wholeWord) {
      wordStart = wordAt(comp, 0);
      wordEnd = wordBefore(comp, comp.length);
    }
  }

  const groupCounter = options.groupBy ? new GroupCounter(options.groupBy) : undefined;
  const order = options.order === "last" ? "last" : "first";
  const maxResults = Math.max(1, Math.min(50, Math.trunc(options.maxResults ?? 20)));
  const requestedContext = groupCounter ? 0 : Math.max(0, Math.min(15, Math.trunc(options.contextLines ?? 0)));
  const timeLimitMs = options.timeLimitMs ?? REGEX_TIME_LIMIT_MS;

  const hits: Array<{ line: number; column: number }> = [];
  let firstHit: { line: number; column: number } | undefined;
  let lastHit: { line: number; column: number } | undefined;
  let totalMatchingLines = 0;
  let stoppedEarly = false;

  const started = performance.now();
  let steps = 0;

  if (toLine >= fromLine && index.lineCount > 0) {
    for (let line = fromLine; line <= toLine; line++) {
      steps++;
      if ((steps & 255) === 0) {
        options.signal?.throwIfAborted();
        if (performance.now() - started >= timeLimitMs || (mode === "regex" && steps >= MAX_REGEX_STEPS)) {
          stoppedEarly = true;
          break;
        }
      }

      const rawLine = index.line(line);
      let matched = false;
      let column = 0;
      let capture: string | undefined;

      if (pattern) {
        pattern.lastIndex = 0;
        const m = pattern.exec(rawLine);
        if (m) {
          matched = true;
          column = m.index;
          capture = m[1];
        }
      } else {
        const haystack = caseSensitive ? rawLine : foldCase(rawLine);
        let at = haystack.indexOf(needle);
        while (at !== -1) {
          if (
            (!wordStart || !wordBefore(rawLine, at)) &&
            (!wordEnd || !wordAt(rawLine, at + needle.length))
          ) {
            matched = true;
            column = at;
            break;
          }
          at = haystack.indexOf(needle, at + 1);
        }
      }

      if (!matched) continue;

      totalMatchingLines++;
      if (groupCounter) {
        groupCounter.add(line, rawLine, capture);
        continue;
      }

      if (order === "last") {
        firstHit ??= { line, column };
        hits.push({ line, column });
        if (hits.length > maxResults) hits.shift();
      } else {
        if (hits.length < maxResults) {
          hits.push({ line, column });
        } else {
          lastHit = { line, column };
        }
      }
    }
  }

  if (groupCounter) {
    return {
      mode,
      query,
      totalMatchingLines,
      stoppedEarly,
      matches: [],
      groups: groupCounter.result(),
    };
  }

  // Auto-context boost when 1-3 matches are found: expand context lines automatically up to 15.
  let effectiveContext = requestedContext;
  let autoContextBoosted = false;
  if (totalMatchingLines >= 1 && totalMatchingLines <= 3) {
    const target = totalMatchingLines === 1 ? AUTO_CONTEXT_SINGLE : AUTO_CONTEXT_FEW;
    if (target > effectiveContext) {
      effectiveContext = target;
      autoContextBoosted = true;
    }
  }

  const matches = hits.map((hit) => buildMatchEntry(index, hit.line, hit.column, effectiveContext));
  const last =
    order === "first" && lastHit && !stoppedEarly
      ? buildMatchEntry(index, lastHit.line, lastHit.column, effectiveContext)
      : undefined;
  const first =
    order === "last" && firstHit && firstHit.line < (hits[0]?.line ?? Number.POSITIVE_INFINITY)
      ? { line: firstHit.line, text: clip(index.line(firstHit.line), firstHit.column) }
      : undefined;

  let nextFromLine: number | undefined;
  if (order === "first" && hits.length > 0 && hits.length < totalMatchingLines) {
    nextFromLine = hits[hits.length - 1]!.line + 1;
  }

  return {
    mode,
    query,
    totalMatchingLines,
    stoppedEarly,
    matches,
    ...(last ? { last } : {}),
    ...(first ? { first } : {}),
    ...(nextFromLine !== undefined ? { nextFromLine } : {}),
    effectiveContextLines: effectiveContext,
    ...(autoContextBoosted ? { autoContextBoosted } : {}),
  };
}
