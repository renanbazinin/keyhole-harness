import type { DocumentMeta } from "./types.js";

// Weighted character-class token estimator (zero node: imports).
// Fitted against modern subword tokenizers (Qwen, Llama, Gemini) across prose, logs, CSV, JSON, code, and non-ASCII scripts.
const WORD = 1.1;
const CASE_CHANGE = 1.3;
const LONG_LETTER = 0.18;
const LONG_AFTER = 6;
const LONG_AFTER_CAPITALS = 3;
const VERY_LONG_LETTER = 0.5;
const VERY_LONG_AFTER = 20;
const DIGIT = 1.05;
const PUNCTUATION = 0.85;
const NEWLINE = 2.0;
const TAB = 1.0;
const LOOSE_SPACE = 0.2;
const SPACE_RUN = 16;
const LATIN_EXTENDED = 0.6;
const GREEK = 0.45;
const CYRILLIC = 0.4;
const HEBREW = 0.55;
const ARABIC = 0.45;
const OTHER_SCRIPT = 0.5;
const HAN = 0.75;
const KANA = 0.6;
const HANGUL = 0.75;
const SURROGATE = 0.55;
const SYMBOL = 1.0;

const isHighSurrogate = (code: number) => code >= 0xd800 && code <= 0xdbff;
const isLowSurrogate = (code: number) => code >= 0xdc00 && code <= 0xdfff;

/**
 * Estimates subword tokens for `text` using weighted character classes.
 * Digits (~1 token each), camelCase/acronyms, punctuation, newlines, and non-ASCII scripts
 * (Hebrew, Arabic, CJK, Cyrillic, Greek) are priced individually.
 */
export function estimateTokens(text: string): number {
  if (!text) return 0;
  return Math.ceil(tokensIn(text, 0, text.length, 0));
}

function tokensIn(text: string, from: number, to: number, tokens: number): number {
  let piece = 0;
  let capitalsInARow = 0;
  let previousWasLower = false;
  let previous = 0; // 1 = space, 2 = ASCII punctuation, 0 = other
  let spaces = 0;

  for (let index = from; index < to; index++) {
    const code = text.charCodeAt(index);
    if (code !== 32) spaces = 0;

    if ((code >= 97 && code <= 122) || (code >= 65 && code <= 90)) {
      const capital = code <= 90;
      if (piece === 0) tokens += WORD;
      else if ((capital && previousWasLower) || (!capital && capitalsInARow >= 2)) {
        tokens += CASE_CHANGE;
        piece = 0;
      }
      piece++;
      if (piece > VERY_LONG_AFTER) tokens += VERY_LONG_LETTER;
      else if (piece > (capital ? LONG_AFTER_CAPITALS : LONG_AFTER)) tokens += LONG_LETTER;
      capitalsInARow = capital ? capitalsInARow + 1 : 0;
      previousWasLower = !capital;
      previous = 0;
      continue;
    }

    piece = 0;
    capitalsInARow = 0;
    previousWasLower = false;

    if (code === 32) {
      if (++spaces > 1 && (spaces - 1) % SPACE_RUN === 0) tokens += 1;
      previous = 1;
      continue;
    }

    if (previous === 1) tokens += LOOSE_SPACE;

    if (code < 0x80) {
      if (code >= 48 && code <= 57) tokens += DIGIT;
      else if (code === 10) tokens += NEWLINE;
      else if (code === 9) tokens += TAB;
      else {
        if (previous !== 2) tokens += PUNCTUATION;
        previous = 2;
        continue;
      }
      previous = 0;
      continue;
    }

    previous = 0;
    if (code < 0xc0) tokens += SYMBOL;
    else if (code < 0x250) tokens += LATIN_EXTENDED;
    else if (code < 0x370) tokens += OTHER_SCRIPT;
    else if (code < 0x400) tokens += GREEK;
    else if (code < 0x530) tokens += CYRILLIC;
    else if (code < 0x590) tokens += OTHER_SCRIPT;
    else if (code < 0x600) tokens += HEBREW;
    else if (code < 0x700) tokens += ARABIC;
    else if (code < 0x2000) tokens += OTHER_SCRIPT;
    else if (code < 0x2e80) tokens += SYMBOL;
    else if (code < 0x3400) tokens += KANA;
    else if (code < 0xac00) tokens += HAN;
    else if (code < 0xd800) tokens += HANGUL;
    else if (code < 0xe000) tokens += SURROGATE;
    else if (code < 0xf900) tokens += SYMBOL;
    else if (code < 0xfb00) tokens += HAN;
    else if (code < 0xff00) tokens += OTHER_SCRIPT;
    else tokens += KANA;
  }
  return tokens;
}

/** Computes UTF-8 byte size and JSON-escaped string byte size in one pass. */
export function textSizes(text: string): { utf8: number; json: number } {
  let utf8 = 0;
  let escapes = 0;
  for (let index = 0; index < text.length; index++) {
    const code = text.charCodeAt(index);
    if (code < 0x80) {
      utf8 += 1;
      if (code === 0x22 || code === 0x5c) escapes += 1;
      else if (code < 0x20) {
        escapes +=
          code === 0x0a || code === 0x09 || code === 0x0d || code === 0x08 || code === 0x0c ? 1 : 5;
      }
    } else if (code < 0x800) {
      utf8 += 2;
    } else if (isHighSurrogate(code) && index + 1 < text.length && isLowSurrogate(text.charCodeAt(index + 1))) {
      utf8 += 4;
      index++;
    } else {
      utf8 += 3;
      if (code >= 0xd800 && code <= 0xdfff) escapes += 3;
    }
  }
  return { utf8, json: utf8 + escapes + 2 };
}

/** Exact UTF-8 byte length of `text` without allocating an encoded copy. */
export function utf8Bytes(text: string): number {
  return textSizes(text).utf8;
}

/** Byte length of `text` when serialized as a JSON string (including surrounding quotes). */
export function jsonBytes(text: string): number {
  return textSizes(text).json;
}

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
