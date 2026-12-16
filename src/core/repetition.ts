// Repetition (degenerate loop) detection, for thinking and answers that start repeating themselves
// (zero node: imports). Ported unchanged from the Studio (tiny-harness-studio, src/state/run.ts).

/** A repeated chunk must be at least this long… */
const LOOP_MIN_UNIT = 20;
/** …and appear this many times back-to-back at the end. */
const LOOP_MIN_COPIES = 6;
const LOOP_MAX_UNIT = 1000;
/** Units shorter than this, or made only of punctuation / spaces ("the the", "!!!!", "|-----"), need LOOP_TINY_RUN. */
const LOOP_WORDY_UNIT = 8;
const LOOP_TINY_RUN = 400;
/** Line loops: the last ~800 characters hold ≤ 2 distinct lines… */
const LOOP_LINE_WINDOW = 800;
/** …and at least this many non-empty lines. */
const LOOP_MIN_LINES = 6;

/** Length of the longest suffix of `text` with period `period`, capped at `cap`. */
function periodicTail(text: string, period: number, cap: number): number {
  const n = text.length;
  const limit = Math.min(cap, n) - period;
  let k = 0;
  while (k < limit && text.charCodeAt(n - 1 - k) === text.charCodeAt(n - 1 - k - period)) k++;
  return period + k;
}

function insideOpenFence(text: string): boolean {
  const fences = text.match(/^[ \t]{0,3}(?:```|~~~)/gm);
  return fences !== null && fences.length % 2 === 1;
}

/**
 * Run length a loop with a short unit (< 20 chars) needs: the literal rule (the smallest multiple of
 * the unit that is ≥ 20 chars, 6 times) for units of 8+ chars with a letter or digit; 400 chars for
 * shorter or punctuation-only units (separators, table borders, "0, 0, 0").
 */
function shortUnitRunNeeded(text: string, unit: number): number {
  if (unit < LOOP_WORDY_UNIT) return LOOP_TINY_RUN;
  if (!/[\p{L}\p{N}]/u.test(text.slice(text.length - unit))) return LOOP_TINY_RUN;
  return LOOP_MIN_COPIES * Math.ceil(LOOP_MIN_UNIT / unit) * unit;
}

/** Smallest period of a loop at the end of `text`, else null. */
function findTailLoop(text: string): number | null {
  const n = text.length;
  if (n < LOOP_MIN_UNIT * LOOP_MIN_COPIES) return null;
  // Repeated lines inside an open code block are often legitimate (quoted logs, arrays):
  // only the line rule applies there.
  if (insideOpenFence(text)) return null;
  let tiny: { unit: number; run: number } | null = null;
  const maxUnit = Math.min(LOOP_MAX_UNIT, Math.floor(n / LOOP_MIN_COPIES));
  for (let p = 1; p <= maxUnit; p++) {
    if (p < LOOP_MIN_UNIT) {
      if (tiny) continue;
      const need = shortUnitRunNeeded(text, p);
      const run = periodicTail(text, p, need);
      if (run >= Math.max(2 * p, LOOP_MIN_UNIT)) {
        if (run >= need) return p;
        // The tail's smallest period: longer periods that it explains are not separate loops.
        tiny = { unit: p, run };
      }
      continue;
    }
    const need = LOOP_MIN_COPIES * p;
    const run = periodicTail(text, p, Math.max(need, tiny ? tiny.run + p : 0));
    // A run explained by a short unit (separator lines, "0, 0, 0", ASCII borders) is not a chunk loop.
    if (tiny && run < tiny.run + p) continue;
    if (run >= need) return p;
  }
  return null;
}

/** Distinct lines of a line loop over the last ~800 characters, else null. */
function findLineLoop(text: string): Set<string> | null {
  const n = text.length;
  if (n < LOOP_LINE_WINDOW) return null;
  const windowStart = text.indexOf("\n", n - LOOP_LINE_WINDOW);
  if (windowStart === -1) return null;
  const end = text.endsWith("\n") ? n - 1 : text.lastIndexOf("\n");
  if (end <= windowStart) return null;
  const lines = text
    .slice(windowStart + 1, end)
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l !== "");
  if (lines.length < LOOP_MIN_LINES) return null;
  const distinct = new Set(lines);
  return distinct.size <= 2 ? distinct : null;
}

/**
 * Conservative degenerate-loop detector for small models. Fires when the end of `text` is the same
 * chunk of ≥ 20 characters repeated ≥ 6 times back-to-back, or when the last ~800 characters are
 * ≥ 6 lines made of at most 2 distinct lines. Units under 8 characters or without a letter / digit
 * ("the the", "!!!!", "|-----", "0, 0, ") need a 400-character run, and chunk loops inside an open
 * code block are ignored, so legitimate tables, lists, separators, code and repeated short words
 * do not trigger it.
 */
export function detectRepetition(text: string): boolean {
  return findTailLoop(text) !== null || findLineLoop(text) !== null;
}

const SENTENCE_END = /[.!?…。！？؟]/;

/**
 * Where to cut a loop whose run starts at `start`: after one full copy, at the first sentence or
 * line end inside the next copy (the run can start a few characters early when the text before the
 * loop ends like the unit does), else at the end of the word the copy ends in.
 */
function firstCopyEnd(text: string, start: number, unit: number): number {
  const from = start + unit;
  const limit = Math.min(text.length, start + 2 * unit);
  for (let c = from; c <= limit; c++) {
    const prev = text.charAt(c - 1);
    if (prev === "\n" || (/\s/.test(prev) && SENTENCE_END.test(text.charAt(c - 2)))) return c;
  }
  let cut = from;
  while (cut < limit && !/\s/.test(text.charAt(cut - 1)) && !/\s/.test(text.charAt(cut))) cut++;
  return cut;
}

/** Cut the loop found by {@link detectRepetition} down to its first copy (text unchanged when none). */
export function trimRepeatedTail(text: string): string {
  const unit = findTailLoop(text);
  if (unit !== null) {
    const start = text.length - periodicTail(text, unit, text.length);
    return text.slice(0, firstCopyEnd(text, start, unit)).trimEnd();
  }
  const distinct = findLineLoop(text);
  if (!distinct) return text;
  // Walk back over complete lines that belong to the loop.
  let lineEnd = text.endsWith("\n") ? text.length - 1 : text.lastIndexOf("\n");
  let regionStart = lineEnd + 1;
  while (lineEnd >= 0) {
    const lineStart = lineEnd === 0 ? 0 : text.lastIndexOf("\n", lineEnd - 1) + 1;
    const line = text.slice(lineStart, lineEnd).trim();
    if (line !== "" && !distinct.has(line)) break;
    regionStart = lineStart;
    if (lineStart === 0) break;
    lineEnd = lineStart - 1;
  }
  // Keep the loop's lines until each distinct line appeared once.
  const seen = new Set<string>();
  let cut = regionStart;
  let pos = regionStart;
  while (pos < text.length) {
    const nl = text.indexOf("\n", pos);
    const end = nl === -1 ? text.length : nl;
    const line = text.slice(pos, end).trim();
    cut = end;
    if (line !== "") {
      seen.add(line);
      if (seen.size >= distinct.size) break;
    }
    if (nl === -1) break;
    pos = nl + 1;
  }
  return text.slice(0, cut).trimEnd();
}
