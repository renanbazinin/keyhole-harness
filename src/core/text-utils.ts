/** Lines longer than this are split so line-based tools return bounded output. */
export const MAX_LINE_CHARACTERS = 2_000;
/** The most splits wrapLongLines numbers (`continued`); past it, it numbers none. A split comes at
 *  most once in 1,600 characters, so only a text of over 1.6 billion characters reaches it. */
export const MAX_LINE_SPLITS = 1_048_576;

// eslint-disable-next-line no-control-regex
const ANSI_ESCAPE = /\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b\n]*(?:\x07|\x1b\\)|[ -/]+[0-~]|[0-~])|(?<![\x80-\xff])\x9b[0-?]+[ -/]*[@-~]/g;

// eslint-disable-next-line no-control-regex
const INVISIBLE = /[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F\u200B\u202A-\u202E\u2060-\u2064\u2066-\u206F\uFEFF]+|\xAD(?!\n)|\uD83C\uDFF4\uDB40\uDC67\uDB40\uDC62\uDB40(?:\uDC65\uDB40\uDC6E\uDB40\uDC67|\uDC73\uDB40\uDC63\uDB40\uDC74|\uDC77\uDB40\uDC6C\uDB40\uDC73)\uDB40\uDC7F|(?:\uDB40[\uDC00-\uDC7F])+/g;
const FLAG_START = 0xd83c;
const NEXT_LINE = /(?<![\x80-\xFF])\x85/g;

export const plural = (count: number, word: string): string => (count === 1 ? word : `${word}s`);

const isHighSurrogate = (code: number) => code >= 0xd800 && code <= 0xdbff;
const isLowSurrogate = (code: number) => code >= 0xdc00 && code <= 0xdfff;

export function sliceWhole(text: string, end: number): string {
  const at = Math.max(0, Math.min(text.length, Math.trunc(end)));
  return at > 0 && at < text.length && isHighSurrogate(text.charCodeAt(at - 1))
    ? text.slice(0, at - 1)
    : text.slice(0, at);
}

const LONE_SURROGATE = /[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/g;

export function wellFormed(text: string): string {
  return /[\ud800-\udfff]/.test(text) ? text.replace(LONE_SURROGATE, "\ufffd") : text;
}

export function wellFormedJson<T>(value: T): T {
  if (typeof value === "string") return wellFormed(value) as T;
  if (Array.isArray(value)) {
    let changed = false;
    const items = value.map((item: unknown) => {
      const fixed = wellFormedJson(item);
      if (fixed !== item) changed = true;
      return fixed;
    });
    return (changed ? items : value) as T;
  }
  if (value !== null && typeof value === "object" && Object.getPrototypeOf(value) === Object.prototype) {
    let changed = false;
    const entries = Object.entries(value).map(([key, item]): [string, unknown] => {
      const fixedKey = wellFormed(key);
      const fixed = wellFormedJson(item);
      if (fixedKey !== key || fixed !== item) changed = true;
      return [fixedKey, fixed];
    });
    return (changed ? Object.fromEntries(entries) : value) as T;
  }
  return value;
}

export function removeInvisible(text: string): string {
  return text.replace(INVISIBLE, (found) => (found.charCodeAt(0) === FLAG_START ? found : ""));
}

export function breaksAtNextLine(text: string): boolean {
  let end = text.length;
  if (end > 0 && text.charCodeAt(end - 1) === 10) end--;
  if (end > 0 && text.charCodeAt(end - 1) === 13) end--;
  const lineFeed = text.indexOf("\n");
  if (lineFeed !== -1 && lineFeed < end) return false;
  const carriageReturn = text.indexOf("\r");
  return carriageReturn === -1 || carriageReturn >= end;
}

const MAY_COMPOSE = /[^\x00-\u02ff]/;
const MAX_MARKS = 30;
const MARK_RUNS = /\p{M}+/gu;
const GRAPHEME_JOINER = 0x034f;
const TABLE_END = 0x20000;
const marks = new Uint8Array(TABLE_END);
const markBlocks = new Uint8Array(TABLE_END >> 12);

function isMark(point: number): boolean {
  if (point >= TABLE_END) return /\p{M}/u.test(String.fromCodePoint(point));
  const block = point >> 12;
  if (markBlocks[block] === 0) {
    markBlocks[block] = 1;
    const points: number[] = [];
    for (let at = block << 12; at < (block + 1) << 12; at++) {
      if (at < 0xd800 || at > 0xdfff) points.push(at);
    }
    for (const [run] of String.fromCodePoint(...points).matchAll(MARK_RUNS)) {
      for (const character of run) marks[character.codePointAt(0)!] = 1;
    }
  }
  return marks[point] === 1;
}

function streamSafe(text: string, first: number): string {
  let pieces: string[] | undefined;
  let copied = 0;
  let run = 0;
  const length = text.length;
  for (let at = first; at < length; at++) {
    const code = text.charCodeAt(at);
    if (code < 0x0300) {
      run = 0;
      continue;
    }
    const low = code >= 0xd800 && code <= 0xdbff ? text.charCodeAt(at + 1) : 0;
    const pair = low >= 0xdc00 && low <= 0xdfff;
    if (pair ? !isMark(((code - 0xd800) << 10) + (low - 0xdc00) + 0x10000) : code === GRAPHEME_JOINER || !isMark(code)) {
      run = 0;
      if (pair) at++;
      continue;
    }
    const weight = code === 0x0344 || code === 0x0f73 || code === 0x0f75 || code === 0x0f81 ? 2 : 1;
    if (run + weight > MAX_MARKS) {
      (pieces ??= []).push(text.slice(copied, at), "\u034f");
      copied = at;
      run = 0;
    }
    run += weight;
    if (pair) at++;
  }
  if (!pieces) return text;
  pieces.push(text.slice(copied));
  return pieces.join("");
}

export function composed(text: string): string {
  const first = text.search(MAY_COMPOSE);
  if (first === -1) return text;
  return streamSafe(text, first).normalize("NFC");
}

function withoutEscapes(text: string): string {
  return text.includes("\x1b") || text.includes("\x9b") ? text.replace(ANSI_ESCAPE, "") : text;
}

/**
 * Strips BOM, normalizes line endings to `\n`, removes ANSI terminal escapes,
 * strips invisible/bidi control characters, and normalizes Unicode to NFC.
 */
export function normalizeText(raw: string): string {
  const withoutBom = raw.charCodeAt(0) === 0xfeff ? raw.slice(1) : raw;
  const nextLines = breaksAtNextLine(withoutBom);
  const unified = withoutEscapes(withoutBom.replace(/\r\n?/g, "\n"));
  const withBreaks = nextLines && unified.includes("\x85") ? unified.replace(NEXT_LINE, "\n") : unified;
  return composed(removeInvisible(withBreaks));
}

const SEARCH_FOLDS: Record<string, string> = {
  "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'", "\u05f3": "'", "\u02bc": "'",
  "\u201c": "\"", "\u201d": "\"", "\u201e": "\"", "\u201f": "\"", "\u2033": "\"", "\u05f4": "\"",
  "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-", "\u05be": "-",
  "\u00a0": " ", "\u2007": " ", "\u2009": " ", "\u200a": " ", "\u202f": " ", "\u2002": " ", "\u2003": " ",
  "\u03c2": "\u03c3",
};
const SEARCH_FOLD = /[\u2018\u2019\u201a\u201b\u2032\u05f3\u02bc\u201c\u201d\u201e\u201f\u2033\u05f4\u2010-\u2015\u2212\u05be\u00a0\u2007\u2009\u200a\u202f\u2002\u2003\u03c2\uff01-\uff5e]/g;

const FOLDED = (() => {
  const table = new Uint16Array(0x10000);
  for (const [from, to] of Object.entries(SEARCH_FOLDS)) table[from.charCodeAt(0)] = to.charCodeAt(0);
  for (let code = 0xff01; code <= 0xff5e; code++) table[code] = code - 0xfee0;
  return table;
})();

/** Length-preserving case and punctuation folding for offset-accurate case-insensitive search. */
export function foldCase(text: string): string {
  let lower = (text.includes("\u0130") ? text.replaceAll("\u0130", "i") : text).toLowerCase();
  if (lower.length !== text.length) {
    let out = "";
    for (let index = 0; index < text.length; index++) {
      const unit = text[index]!;
      const folded = unit.toLowerCase();
      out += folded.length === 1 ? folded : unit;
    }
    lower = out;
  }
  SEARCH_FOLD.lastIndex = 0;
  if (!SEARCH_FOLD.test(lower)) return lower;
  const codes = new Uint16Array(lower.length);
  for (let index = 0; index < lower.length; index++) {
    const code = lower.charCodeAt(index);
    codes[index] = FOLDED[code] || code;
  }
  const parts: string[] = [];
  for (let at = 0; at < codes.length; at += 8_192) {
    parts.push(String.fromCharCode(...codes.subarray(at, at + 8_192)));
  }
  return parts.join("");
}

/** Splits lines longer than `limit` so every line remains safely addressable by line tools. */
export function wrapLongLines(
  text: string,
  limit = MAX_LINE_CHARACTERS,
): { text: string; wrapped: number; continued?: number[] } {
  let longest = 0;
  let start = 0;
  for (let end = text.indexOf("\n"); ; end = text.indexOf("\n", start)) {
    const stop = end === -1 ? text.length : end;
    if (stop - start > longest) longest = stop - start;
    if (end === -1 || longest > limit) break;
    start = end + 1;
  }
  if (longest <= limit) return { text, wrapped: 0 };

  let wrapped = 0;
  const lines = text.split("\n");
  const out: string[] = [];
  let continued: number[] | undefined = [];
  const pushPiece = (part: string, first: boolean) => {
    out.push(part);
    if (first || !continued) return;
    if (continued.length < MAX_LINE_SPLITS) continued.push(out.length);
    else continued = undefined;
  };
  for (const line of lines) {
    if (line.length <= limit) {
      out.push(line);
      continue;
    }
    wrapped++;
    let rest = line;
    let first = true;
    while (rest.length > limit) {
      const window = rest.slice(0, limit);
      const soft = Math.max(
        window.lastIndexOf(" "),
        window.lastIndexOf(","),
        window.lastIndexOf(";"),
        window.lastIndexOf("}"),
      );
      let cut = soft > limit * 0.8 ? soft + 1 : limit;
      if (isHighSurrogate(rest.charCodeAt(cut - 1)) && isLowSurrogate(rest.charCodeAt(cut))) cut--;
      pushPiece(rest.slice(0, cut), first);
      first = false;
      rest = rest.slice(cut);
    }
    pushPiece(rest, false);
  }
  return {
    text: out.join("\n"),
    wrapped,
    ...(continued && continued.length > 0 ? { continued } : {}),
  };
}

/** Splits normalized text into lines (a trailing newline does not create a trailing empty line). */
export function splitLines(text: string): string[] {
  if (!text) return [];
  const trimmed = text.endsWith("\n") ? text.slice(0, -1) : text;
  if (!trimmed && text === "\n") return [""];
  return trimmed.split("\n");
}

/** Formats 1-based numbered lines: `"12| text"`. */
export function numberLines(lines: readonly string[], from = 1): string {
  return lines.map((text, index) => `${from + index}| ${text}`).join("\n");
}

/** One line for the UI: line breaks and runs of white space become one space. */
export function stepLine(text: string): string {
  return text.replace(/[\r\n\t]+/g, " ").replace(/\s+/g, " ").trim();
}

/** Fast 1-based line lookups over a string. */
export class LineIndex {
  readonly starts: Uint32Array;
  readonly lineCount: number;

  constructor(private readonly text: string, knownStarts?: Uint32Array) {
    if (knownStarts) {
      this.starts = knownStarts;
      this.lineCount = knownStarts.length;
      return;
    }
    let count = 1;
    for (let at = text.indexOf("\n"); at !== -1; at = text.indexOf("\n", at + 1)) count++;
    if (text.endsWith("\n")) count--;
    count = Math.max(count, text.length === 0 ? 0 : 1);
    this.starts = new Uint32Array(count);
    let line = 1;
    for (let at = text.indexOf("\n"); at !== -1 && line < count; at = text.indexOf("\n", at + 1)) {
      this.starts[line++] = at + 1;
    }
    this.lineCount = count;
  }

  lineAt(offset: number): number {
    if (this.lineCount === 0) return 1;
    let low = 0;
    let high = this.lineCount - 1;
    while (low < high) {
      const middle = (low + high + 1) >> 1;
      if ((this.starts[middle] ?? 0) <= offset) low = middle;
      else high = middle - 1;
    }
    return low + 1;
  }

  startOf(line: number): number {
    return this.starts[line - 1] ?? this.text.length;
  }

  endOf(line: number): number {
    const next = this.starts[line];
    if (next !== undefined) return next - 1;
    return this.text.endsWith("\n") ? this.text.length - 1 : this.text.length;
  }

  line(line: number): string {
    if (line < 1 || line > this.lineCount) return "";
    return this.text.slice(this.startOf(line), this.endOf(line));
  }

  piece(first: number, last: number): { text: string; lines: LineIndex } {
    const start = this.startOf(first);
    const end = last < this.lineCount ? this.starts[last]! : this.text.length;
    const starts = new Uint32Array(last - first + 1);
    for (let line = 0; line < starts.length; line++) starts[line] = this.starts[first - 1 + line]! - start;
    const text = this.text.slice(start, end);
    return { text, lines: new LineIndex(text, starts) };
  }
}

/** Yields to the browser/JS event loop so long-running scans never freeze UI rendering. */
export async function yieldToEventLoop(): Promise<void> {
  await new Promise<void>((resolve) => setTimeout(resolve, 0));
}
