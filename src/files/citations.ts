import { mergeRanges } from "./masking.js";
import type { CitationReport, Evidence, LineCitation, NumberRange } from "./types.js";

const POINTS = /[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]/gu;
const DIRECTION_MARKS = /[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/gu;
const plain = (text: string) => text.replace(POINTS, "").replace(DIRECTION_MARKS, "");

const EDGE_BEFORE = String.raw`(?<![\p{L}\p{N}_])`;
const EDGE_AFTER = String.raw`(?![\p{L}\p{N}_])`;
const RANGE_END = String.raw`(?:\s*[-–—־]\s*|\s+(?:to|עד)\s+)`;
const LINE_LETTER = String.raw`[Ll][ \u00a0]?`;
const NUMBER = String.raw`(\d{1,3}(?:,\d{3}){1,2}|\d{1,9})`;
const numberOf = (written: string) => Number(written.replaceAll(",", ""));

const FORMS: Array<{ pattern: RegExp; form: "line" | "row"; bare: boolean }> = [
  {
    pattern: new RegExp(
      String.raw`${EDGE_BEFORE}${LINE_LETTER}${NUMBER}(?:${RANGE_END}(?:${LINE_LETTER})?${NUMBER})?${EDGE_AFTER}`,
      "gu",
    ),
    form: "line",
    bare: true,
  },
  {
    pattern: new RegExp(
      String.raw`${EDGE_BEFORE}[Ll]ines?\s+${NUMBER}(?:${RANGE_END}${NUMBER})?${EDGE_AFTER}`,
      "gu",
    ),
    form: "line",
    bare: false,
  },
  {
    pattern: new RegExp(
      String.raw`${EDGE_BEFORE}[Rr]ows?\s+${NUMBER}(?:${RANGE_END}${NUMBER})?${EDGE_AFTER}`,
      "gu",
    ),
    form: "row",
    bare: false,
  },
  {
    pattern: new RegExp(
      String.raw`${EDGE_BEFORE}[בלמוהכש]{0,2}שור(?:ה|ות)\s+(?:(?:מס['׳]?|מספר)\s*)?${NUMBER}(?:${RANGE_END}${NUMBER})?${EDGE_AFTER}`,
      "gu",
    ),
    form: "row",
    bare: false,
  },
];

const NAME_DISTANCE = 48;
const CLAUSE_BREAK = /[,;.!?]|(?<!\p{L})(?:and|ו)(?!\p{L})/iu;
const INTRODUCED = /^\s*(?:of|in|from|בקובץ|מקובץ|בגיליון|של)\s*$/iu;
const LISTED = /^\s*[,:]\s*$/u;
const escaped = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

type Cited = { start: number; end: number; from: number; to: number; form: "line" | "row"; bare: boolean };
type Named = { from: number; start: number; end: number; ids: string[] };

function firstFrom<T>(items: T[], key: (item: T) => number, value: number): number {
  let lo = 0;
  let hi = items.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (key(items[mid]!) < value) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function citationsIn(text: string): Cited[] {
  let kept: Cited[] = [];
  for (const { pattern, form, bare } of FORMS) {
    const added: Cited[] = [];
    let next = 0;
    for (const match of text.matchAll(pattern)) {
      const start = match.index;
      const end = start + match[0].length;
      while (next < kept.length && kept[next]!.end <= start) next++;
      if (next < kept.length && kept[next]!.start < end) continue;
      const first = numberOf(match[1]!);
      const second = match[2] === undefined ? first : numberOf(match[2]);
      if (first < 1 || second < 1) continue;
      added.push({ start, end, from: Math.min(first, second), to: Math.max(first, second), form, bare });
    }
    const merged: Cited[] = [];
    let l = 0;
    let r = 0;
    while (l < kept.length || r < added.length) {
      if (r >= added.length || (l < kept.length && kept[l]!.start < added[r]!.start)) merged.push(kept[l++]!);
      else merged.push(added[r++]!);
    }
    kept = merged;
  }
  return kept;
}

function namesIn(text: string, names: Map<string, string[]>): Named[] {
  const aliases = new Map<string, Set<string>>();
  const alias = (name: string, ids: string[]) => {
    const key = name.toLocaleLowerCase();
    const seen = aliases.get(key) ?? new Set<string>();
    for (const id of ids) seen.add(id);
    aliases.set(key, seen);
  };
  for (const [written, ids] of names) {
    const clean = plain(written);
    if (!clean.trim()) continue;
    alias(clean, ids);
    const dot = clean.lastIndexOf(".");
    if (dot >= 3) alias(clean.slice(0, dot), ids);
  }

  const hits: Named[] = [];
  for (const [name, ids] of aliases) {
    const pattern = new RegExp(
      String.raw`${EDGE_BEFORE}(?:[בלמוהכש]{1,2}[-־]?)?(${escaped(name)})${EDGE_AFTER}`,
      "giud",
    );
    for (const match of text.matchAll(pattern)) {
      const [start, end] = match.indices![1]!;
      hits.push({ from: match.index, start, end, ids: [...ids] });
    }
  }
  hits.sort((a, b) => a.start - b.start || b.end - b.start - (a.end - a.start));
  const kept: Named[] = [];
  for (const hit of hits) {
    const last = kept.at(-1);
    if (last && hit.start < last.end) continue;
    kept.push(hit);
  }
  return kept;
}

function parenthesesOf(text: string): (start: number, end: number) => [number, number] | undefined {
  const marks: number[] = [];
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code === 0x28 || code === 0x29 || code === 0x0a) marks.push(i);
  }
  return (start, end) => {
    const before = firstFrom(marks, (m) => m, start) - 1;
    if (before < 0 || text[marks[before]!] !== "(") return undefined;
    const after = firstFrom(marks, (m) => m, end);
    return after < marks.length && text[marks[after]!] === ")" ? [marks[before]!, marks[after]! + 1] : undefined;
  };
}

const near = (text: string, from: number, to: number) =>
  to - from <= NAME_DISTANCE && !text.slice(from, to).includes("\n");

function distance(text: string, from: number, to: number, broken: boolean): number {
  if (to - from > 2 * NAME_DISTANCE) return to - from + NAME_DISTANCE;
  return to - from + (broken || CLAUSE_BREAK.test(text.slice(from, to)) ? NAME_DISTANCE : 0);
}

function nearer(
  text: string,
  cited: Cited,
  before: Named | undefined,
  after: Named | undefined,
): Named | undefined {
  if (!before || !after) return before ?? after;
  const ahead = text.slice(cited.end, after.from);
  if (INTRODUCED.test(ahead)) return after;
  const back = LISTED.test(text.slice(before.end, cited.start))
    ? cited.start - before.end
    : distance(text, before.end, cited.start, text[cited.start] === "ו");
  const far = distance(text, cited.end, after.from, after.from < after.start && text[after.from] === "ו");
  return far < back ? after : before;
}

function nameOf(
  text: string,
  cited: Cited,
  named: Named[],
  around: [number, number] | undefined,
): Named | undefined {
  const following = firstFrom(named, (hit) => hit.start, cited.end);
  const before = named[firstFrom(named, (hit) => hit.end, cited.start + 1) - 1];
  const after = named[following];
  if (around) {
    const inside = nearer(
      text,
      cited,
      before && before.start >= around[0] ? before : undefined,
      after && after.end <= around[1] ? after : undefined,
    );
    if (inside) return inside;
  }
  return nearer(
    text,
    cited,
    before && near(text, before.end, cited.start) ? before : undefined,
    after && near(text, cited.end, after.from) ? after : undefined,
  );
}

function firstNotShown(shown: NumberRange[] | "whole", from: number, to: number): number | undefined {
  if (shown === "whole") return undefined;
  const holding = shown[firstFrom(shown, (range) => range[0], from + 1) - 1];
  if (!holding || holding[1] < from) return from;
  return holding[1] >= to ? undefined : holding[1] + 1;
}

/**
 * Parses `(filename L123)` / `(filename L10-L25)` / `line 12` citations in `text`
 * and verifies every cited line against collected `evidence`.
 */
export function checkCitations(
  text: string,
  evidence: readonly Evidence[],
  names: Record<string, string>,
): CitationReport {
  const citations: LineCitation[] = [];
  const report: CitationReport = {
    checked: 0,
    supported: 0,
    unchecked: 0,
    unsupported: [],
    citations,
  };
  if (typeof text !== "string" || !text) return report;

  const nameById = new Map<string, string>(
    Object.entries(names).filter((entry): entry is [string, string] => typeof entry[1] === "string"),
  );
  for (const entry of evidence) {
    if (typeof entry.document === "string" && !nameById.has(entry.documentId)) {
      nameById.set(entry.documentId, entry.document);
    }
  }

  const shown = new Map<string, NumberRange[] | "whole">();
  for (const entry of evidence) {
    const before = shown.get(entry.documentId);
    if (before === "whole") continue;
    if (entry.whole === true && !Array.isArray(entry.lines)) {
      shown.set(entry.documentId, "whole");
    } else if (entry.lines?.length) {
      shown.set(entry.documentId, mergeRanges([...(before ?? []), ...entry.lines]));
    }
  }

  const byName = new Map<string, string[]>();
  for (const [id, name] of nameById) {
    byName.set(name, [...(byName.get(name) ?? []), id]);
  }
  const only = nameById.size === 1 ? [...nameById.keys()] : undefined;

  const read = plain(text);
  const named = namesIn(read, byName);
  const parens = parenthesesOf(read);

  for (const one of citationsIn(read)) {
    const overlapping = named[firstFrom(named, (hit) => hit.end, one.start + 1)];
    if (overlapping && overlapping.start < one.end) continue;
    const around = parens(one.start, one.end);
    const hit = nameOf(read, one, named, around);
    if (!hit && one.bare && !around) continue;

    const ids = hit?.ids ?? only;
    const lines = { from: one.from, to: one.to, form: one.form };
    if (!ids?.length) {
      report.unchecked++;
      citations.push({ ...lines, status: "unchecked" });
      continue;
    }

    report.checked++;
    const missing = ids.map((id) => firstNotShown(shown.get(id) ?? [], one.from, one.to));
    const showing = missing.findIndex((line) => line === undefined);
    const id = ids[Math.max(0, showing)]!;
    const status = showing >= 0 ? "supported" : "unsupported";
    citations.push({
      document: nameById.get(id) ?? id,
      documentId: id,
      ...lines,
      status,
    });
    if (status === "supported") {
      report.supported++;
    } else {
      report.unsupported.push({
        document: nameById.get(ids[0]!) ?? ids[0]!,
        line: missing[0]!,
      });
    }
  }

  return report;
}
