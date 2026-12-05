import { sliceWhole } from "../core/text-utils.js";
import type {
  CsvColumnProfile,
  CsvProfile,
  DocumentFormat,
  LogIssue,
  LogProfile,
  OutlineEntry,
} from "./types.js";

const MAX_OUTLINE_ENTRIES = 400;
const MAX_TEMPLATES = 50_000;

export const TIMESTAMP =
  /\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?|\b\d{4}\/\d{2}\/\d{2} \d{2}:\d{2}:\d{2}|\b\d{2}\/[A-Z][a-z]{2}\/\d{4}:\d{2}:\d{2}:\d{2}(?: [+-]\d{4})?|\b[A-Z][a-z]{2} {1,2}\d{1,2} \d{2}:\d{2}:\d{2}/;

const LINE_START_TIMESTAMP =
  /^\[?(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}|\d{4}\/\d{2}\/\d{2} \d{2}:\d{2}|\d{2}\/\d{2}\/\d{4}|\d{2}\.\d{2}\.\d{4} \d{2}:\d{2}|\w{3} {1,2}\d{1,2} \d{2}:\d{2}:\d{2}|\d{2}:\d{2}:\d{2})/;

const LOG_LINE =
  /^(?:\d{1,3}(?:\.\d{1,3}){3} \S+ \S+ \[\d{2}\/\w{3}\/\d{4}:|\{.*"(?:level|severity|time|timestamp|ts|@timestamp)"\s*:|[IWEF]\d{4} \d{2}:\d{2}:\d{2}|(?:time|ts|level|lvl)=)/;

const LEVEL = /\b(FATAL|CRITICAL|ERROR|ERR|WARN|WARNING|INFO|DEBUG|TRACE)\b/;
const MARKED_LEVEL =
  /(?:\[|\b(?:level|lvl|severity)=\s*"?|"(?:level|severity)"\s*:\s*")(fatal|critical|crit|emerg|alert|error|err|warning|warn|notice|info|debug|trace)\b/i;
const NUMBER_LEVEL = /"level"\s*:\s*(10|20|30|40|50|60)\b/;
const NUMBER_LEVELS: Record<string, string> = {
  10: "TRACE",
  20: "DEBUG",
  30: "INFO",
  40: "WARN",
  50: "ERROR",
  60: "FATAL",
};
const LETTER_LEVEL = /^([IWEF])\d{4} \d{2}:\d{2}:\d{2}/;
const LETTER_LEVELS: Record<string, string> = {
  I: "INFO",
  W: "WARN",
  E: "ERROR",
  F: "FATAL",
};
const LEVEL_NAMES: Record<string, string> = {
  ERR: "ERROR",
  WARNING: "WARN",
  CRITICAL: "FATAL",
  CRIT: "FATAL",
  EMERG: "FATAL",
  ALERT: "FATAL",
  NOTICE: "INFO",
};

const MONTHS: Record<string, string> = {
  jan: "01", feb: "02", mar: "03", apr: "04", may: "05", jun: "06",
  jul: "07", aug: "08", sep: "09", oct: "10", nov: "11", dec: "12",
};

type TimeParts = {
  year?: string;
  month: string;
  day: string;
  hour: string;
  minute: string;
  order?: "dmy" | "as-written";
};

const STAMPS: Array<{ pattern: RegExp; parts: (match: RegExpExecArray) => TimeParts | undefined }> = [
  {
    pattern: /(?<![\d.])(\d{4})[-/](\d{2})[-/](\d{2})[T ](\d{2}):(\d{2})/,
    parts: (match) => ({
      year: match[1]!,
      month: match[2]!,
      day: match[3]!,
      hour: match[4]!,
      minute: match[5]!,
    }),
  },
  {
    pattern: /(?<!\d)(\d{2})\/([A-Z][a-z]{2})\/(\d{4}):(\d{2}):(\d{2})/,
    parts: (match) => {
      const month = MONTHS[match[2]!.toLowerCase()];
      return month
        ? { year: match[3]!, month, day: match[1]!, hour: match[4]!, minute: match[5]! }
        : undefined;
    },
  },
  {
    pattern: /"(?:time|ts|timestamp|@timestamp)"\s*:\s*(\d{10}(?:\d{3})?)(?![\d.])/,
    parts: (match) => {
      const value = Number(match[1]!);
      const date = new Date(match[1]!.length === 13 ? value : value * 1_000);
      if (Number.isNaN(date.getTime())) return undefined;
      const iso = date.toISOString();
      return {
        year: iso.slice(0, 4),
        month: iso.slice(5, 7),
        day: iso.slice(8, 10),
        hour: iso.slice(11, 13),
        minute: iso.slice(14, 16),
      };
    },
  },
  {
    pattern: /(?<![\d.])(\d{1,2})([./])(\d{1,2})\2(\d{4})[ T,]+(\d{1,2}):(\d{2})/,
    parts: (match) => ({
      year: match[4]!,
      month: match[3]!.padStart(2, "0"),
      day: match[1]!.padStart(2, "0"),
      hour: match[5]!.padStart(2, "0"),
      minute: match[6]!,
      order: match[2] === "." ? "dmy" : "as-written",
    }),
  },
  {
    pattern: /(?<![A-Za-z])([A-Z][a-z]{2}) {1,2}(\d{1,2}) (\d{2}):(\d{2}):\d{2}/,
    parts: (match) => {
      const month = MONTHS[match[1]!.toLowerCase()];
      return month
        ? { month, day: match[2]!.padStart(2, "0"), hour: match[3]!, minute: match[4]! }
        : undefined;
    },
  },
  {
    pattern: /^[IWEF](\d{2})(\d{2}) (\d{2}):(\d{2}):\d{2}/,
    parts: (match) => ({
      month: match[1]!,
      day: match[2]!,
      hour: match[3]!,
      minute: match[4]!,
    }),
  },
];

function dateKey(parts: TimeParts): string {
  if (parts.order === "as-written") return `${parts.day}/${parts.month}/${parts.year}`;
  return parts.year ? `${parts.year}-${parts.month}-${parts.day}` : `${parts.month}-${parts.day}`;
}

/** Extracts the raw timestamp string on a line if present. */
export function extractTimestamp(line: string): string | undefined {
  return TIMESTAMP.exec(line)?.[0];
}

/** Extracts a bucketed time key (`minute`, `hour`, or `day`) from a log line's timestamp. */
export function timeKey(line: string, unit: "minute" | "hour" | "day"): string | undefined {
  for (const { pattern, parts: partsOf } of STAMPS) {
    const match = pattern.exec(line);
    if (!match) continue;
    const parts = partsOf(match);
    if (!parts) continue;
    const date = dateKey(parts);
    return unit === "day" ? date : `${date} ${parts.hour}:${unit === "hour" ? "00" : parts.minute}`;
  }
  return undefined;
}

/** Returns the normalized uppercase log level of `line`, or `undefined`. */
export function levelOf(line: string): string | undefined {
  const raw =
    LEVEL.exec(line)?.[1] ??
    MARKED_LEVEL.exec(line)?.[1]?.toUpperCase() ??
    NUMBER_LEVELS[NUMBER_LEVEL.exec(line)?.[1] ?? ""] ??
    LETTER_LEVELS[LETTER_LEVEL.exec(line)?.[1] ?? ""];
  return raw === undefined ? undefined : LEVEL_NAMES[raw] ?? raw;
}

/** Detects whether `lines` look like a log file (>=40% timestamped/leveled lines in first 200 non-empty). */
export function looksLikeLog(lines: readonly string[]): boolean {
  const sample: string[] = [];
  for (let index = 0; index < lines.length && sample.length < 200; index++) {
    if (lines[index]!.trim()) sample.push(lines[index]!);
  }
  if (sample.length < 5) return false;
  const hits = sample.filter((line) => {
    const trimmed = line.trim();
    return (
      LINE_START_TIMESTAMP.test(trimmed) ||
      LOG_LINE.test(trimmed) ||
      /^\[?(FATAL|CRITICAL|ERROR|ERR|WARN|WARNING|INFO|DEBUG|TRACE)\b/i.test(trimmed)
    );
  }).length;
  return hits / sample.length >= 0.4;
}

const CODE_LINE =
  /^(?:#!\/|#include\b|import\s+[\w{*"']|from\s+[\w.]+\s+import\b|def\s+\w+\s*\(|async\s+def\s+\w+\s*\(|class\s+\w+[\s:({]|export\s+(?:async\s+)?(?:function|class|interface|type|const|enum)\b|(?:async\s+)?function\s*(?:\w+\s*)?\(|package\s+[\w.]+;?\s*$|using\s+[\w.]+;\s*$)/;
const CODE_LIKE_LINE =
  /^(?:(?:const|let|var|export|public|private|protected|return|interface|type|enum)\s|(?:if|for|while|switch)\s*\(|echo\s|set\s+-\w|[A-Za-z_][\w.-]*\s*=\s*\S|[}\])];?$)/;

export function looksLikeCode(lines: readonly string[]): boolean {
  let likely = 0;
  for (let index = 0; index < lines.length && index < 300; index++) {
    const line = (lines[index] ?? "").trim();
    if (!line) continue;
    if (CODE_LINE.test(line)) return true;
    if ((CODE_LIKE_LINE.test(line) || line.endsWith("{") || line.endsWith(";")) && ++likely >= 3) return true;
  }
  return false;
}

/** Normalizes variable log tokens into placeholders `<id>`, `<ip>`, `<hex>`, `<s>`, `<n>`. */
export function logTemplate(line: string): string {
  const template = line
    .replace(TIMESTAMP, "")
    .replace(/^\W*\d{2}:\d{2}:\d{2}(?:[.,]\d+)?/, "")
    .replace(/\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/gi, "<id>")
    .replace(/\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b/g, "<ip>")
    .replace(/\b0x[0-9a-f]+\b|\b[0-9a-f]{12,}\b/gi, "<hex>")
    .replace(/"[^"]{0,200}"|'[^']{0,200}'/g, "<s>")
    .replace(/\d+(?:\.\d+)?/g, "<n>")
    .replace(/\s+/g, " ")
    .trim();
  return sliceWhole(template, 180);
}

/** Builds a compact statistical profile of log levels, time bounds, and top problem templates. */
export function buildLogProfile(lines: readonly string[]): LogProfile {
  const levels: Record<string, number> = {};
  const templates = new Map<string, LogIssue>();
  let firstTimestamp: string | undefined;
  let lastTimestamp: string | undefined;

  for (let index = 0; index < lines.length; index++) {
    const line = lines[index] ?? "";
    const stamp = TIMESTAMP.exec(line)?.[0];
    if (stamp) {
      firstTimestamp ??= stamp;
      lastTimestamp = stamp;
    }
    const level = levelOf(line);
    if (!level) continue;
    levels[level] = (levels[level] ?? 0) + 1;
    if (level !== "ERROR" && level !== "FATAL" && level !== "WARN") continue;
    const template = logTemplate(line);
    const existing = templates.get(template);
    if (existing) {
      existing.count++;
      existing.lastLine = index + 1;
    } else if (templates.size < MAX_TEMPLATES) {
      templates.set(template, {
        template,
        level,
        count: 1,
        firstLine: index + 1,
        lastLine: index + 1,
      });
    }
  }

  const severity = (issue: LogIssue) => (issue.level === "FATAL" ? 2 : issue.level === "ERROR" ? 1 : 0);
  const topIssues = [...templates.values()]
    .sort((left, right) => severity(right) - severity(left) || right.count - left.count)
    .slice(0, 15);

  return {
    levels,
    ...(firstTimestamp ? { firstTimestamp } : {}),
    ...(lastTimestamp ? { lastTimestamp } : {}),
    topIssues,
  };
}

const FENCE = /^\s{0,3}(`{3,}|~{3,})/;

class Fences {
  private open: string | undefined;
  inside(line: string): boolean {
    const fence = FENCE.exec(line)?.[1];
    if (this.open !== undefined) {
      if (fence && fence[0] === this.open[0] && fence.length >= this.open.length && line.trim() === fence) {
        this.open = undefined;
      }
      return true;
    }
    if (fence) {
      this.open = fence;
      return true;
    }
    return false;
  }
}

export function pickOutline<T extends { level: number }>(entries: T[]): T[] {
  if (entries.length <= MAX_OUTLINE_ENTRIES) return entries;
  let minLevel = Number.POSITIVE_INFINITY;
  for (const entry of entries) if (entry.level < minLevel) minLevel = entry.level;
  const top = entries.filter((entry) => entry.level === minLevel);
  const pool = top.length >= 20 ? top : entries;
  if (pool.length <= MAX_OUTLINE_ENTRIES) return pool;
  const step = pool.length / MAX_OUTLINE_ENTRIES;
  return Array.from({ length: MAX_OUTLINE_ENTRIES }, (_, index) => pool[Math.floor(index * step)]!);
}

const hashLine = (line: string | undefined) => /^\s*#{1,6}\s/.test(line ?? "");

function textOutlineEntry(
  lines: readonly string[],
  index: number,
  hashes: "all" | "strict" | "none",
): OutlineEntry | undefined {
  const line = (lines[index] ?? "").trim();
  if (!line || line.length > 120) return undefined;
  const previousBlank = index === 0 || !(lines[index - 1] ?? "").trim();
  const markdown = /^(#{1,6})\s+(.+)$/.exec(line);
  if (markdown) {
    if (hashes === "none" || (hashes === "strict" && (!previousBlank || hashLine(lines[index + 1])))) {
      return undefined;
    }
    return {
      line: index + 1,
      level: markdown[1]!.length,
      title: markdown[2]!.trim(),
      kind: "heading",
    };
  }
  if (/^(chapter|part|book|section|appendix|פרק|חלק|נספח)(?=[\s:.\d]|$)/iu.test(line) && previousBlank) {
    return {
      line: index + 1,
      level: /^(part|book|חלק)(?=[\s:.\d]|$)/iu.test(line) ? 1 : 2,
      title: line,
      kind: "section",
    };
  }
  if (/^\d+(\.\d+){0,2}\s+\S/.test(line) && previousBlank && line.length <= 80 && !/[.:;,]$/.test(line)) {
    return {
      line: index + 1,
      level: (line.split(" ")[0]!.match(/\./g)?.length ?? 0) + 2,
      title: line,
      kind: "section",
    };
  }
  if (
    previousBlank &&
    line.length >= 4 &&
    line.length <= 60 &&
    /\p{Lu}/u.test(line) &&
    line === line.toUpperCase() &&
    /\p{L}{3}/u.test(line)
  ) {
    return { line: index + 1, level: 2, title: line, kind: "section" };
  }
  return undefined;
}

/** Code symbol outline patterns for JS/TS and Python. */
function codeSymbolEntry(rawLine: string, index: number): OutlineEntry | undefined {
  const indent = rawLine.match(/^(\s*)/)?.[1]?.length ?? 0;
  const line = rawLine.trim();
  if (!line || line.startsWith("//") || line.startsWith("#") || line.startsWith("*")) return undefined;

  const level = indent >= 2 ? 2 : 1;

  // Python def / class
  const pyClass = /^class\s+([A-Za-z_]\w*)/.exec(line);
  if (pyClass && line.includes(":")) {
    return { line: index + 1, level, title: `class ${pyClass[1]}`, kind: "class" };
  }
  const pyDef = /^(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(/.exec(line);
  if (pyDef) {
    return { line: index + 1, level, title: `def ${pyDef[1]}()`, kind: "function" };
  }

  // JS/TS exports & declarations
  const tsClass = /^(export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)/.exec(line);
  if (tsClass) {
    const prefix = tsClass[1] ? "export " : "";
    return { line: index + 1, level, title: `${prefix}class ${tsClass[2]}`, kind: "class" };
  }
  const tsInterface = /^(export\s+)?interface\s+([A-Za-z_$][\w$]*)/.exec(line);
  if (tsInterface) {
    const prefix = tsInterface[1] ? "export " : "";
    return { line: index + 1, level, title: `${prefix}interface ${tsInterface[2]}`, kind: "interface" };
  }
  const tsType = /^(export\s+)?type\s+([A-Za-z_$][\w$]*)\s*=/.exec(line);
  if (tsType) {
    const prefix = tsType[1] ? "export " : "";
    return { line: index + 1, level, title: `${prefix}type ${tsType[2]}`, kind: "type" };
  }
  const tsFn = /^(export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*[<(]/.exec(line);
  if (tsFn) {
    const prefix = tsFn[1] ? "export " : "";
    return { line: index + 1, level, title: `${prefix}function ${tsFn[2]}()`, kind: "function" };
  }
  const tsExportConst = /^export\s+(?:const|let|enum)\s+([A-Za-z_$][\w$]*)/.exec(line);
  if (tsExportConst) {
    return { line: index + 1, level, title: `export ${tsExportConst[1]}`, kind: "export" };
  }
  // Arrow function top-level declaration
  const tsConstArrow = /^(?:const|let)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>/.exec(line);
  if (tsConstArrow && indent === 0) {
    return { line: index + 1, level: 1, title: `const ${tsConstArrow[1]} = () =>`, kind: "function" };
  }
  return undefined;
}

/**
 * Builds an outline for prose/Markdown (headings, chapters, numbered sections) or source code
 * (JS/TS/Python functions, classes, exports, interfaces, types).
 */
export function buildOutline(lines: readonly string[], format: DocumentFormat): OutlineEntry[] {
  if (format === "log" || format === "json" || format === "jsonl" || format === "csv") return [];

  if (format === "code") {
    const entries: OutlineEntry[] = [];
    for (let index = 0; index < lines.length; index++) {
      const entry = codeSymbolEntry(lines[index] ?? "", index);
      if (entry) entries.push(entry);
    }
    return pickOutline(entries);
  }

  const entries: OutlineEntry[] = [];
  const fences = new Fences();
  const hashes: "all" | "strict" | "none" =
    format === "text" ? (looksLikeCode(lines) ? "none" : "strict") : "all";
  for (let index = 0; index < lines.length; index++) {
    if (fences.inside(lines[index] ?? "")) continue;
    const entry = textOutlineEntry(lines, index, hashes);
    if (entry) entries.push(entry);
  }
  return pickOutline(entries);
}

function splitCsvFields(line: string, separator: string): string[] {
  const fields: string[] = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i]!;
    if (quoted) {
      if (ch === "\"") {
        if (line[i + 1] === "\"") {
          field += "\"";
          i++;
        } else {
          quoted = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === "\"" && field.trim() === "") {
      quoted = true;
      field = "";
    } else if (ch === separator) {
      fields.push(field.trim());
      field = "";
    } else {
      field += ch;
    }
  }
  fields.push(field.trim());
  return fields;
}

function detectCsvSeparator(lines: readonly string[]): string {
  const sample = lines.slice(0, 15).filter((l) => l.trim().length > 0);
  let best = ",";
  let bestScore = -1;
  for (const sep of [",", ";", "\t", "|"]) {
    const counts = sample.map((l) => splitCsvFields(l, sep).length - 1).filter((c) => c > 0);
    if (counts.length === 0) continue;
    const freq = new Map<number, number>();
    let common = counts[0]!;
    for (const c of counts) {
      const n = (freq.get(c) ?? 0) + 1;
      freq.set(c, n);
      if (n > (freq.get(common) ?? 0)) common = c;
    }
    const score = counts.filter((c) => c === common).length * 1_000 + common;
    if (score > bestScore) {
      bestScore = score;
      best = sep;
    }
  }
  return best;
}

const ISO_DATE_VALUE = /^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?/;
const NUM_VALUE = /^[-+]?(?:[$€£¥₪]\s*)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?$/;
const BOOL_VALUE = /^(?:true|false|yes|no)$/i;

function parseNumericCell(raw: string): number | undefined {
  const cleaned = raw.trim().replace(/^[$€£¥₪]\s*/, "").replace(/%$/, "").replace(/,/g, "");
  if (!cleaned) return undefined;
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : undefined;
}

/** Builds a column/type/sample profile for a CSV or TSV file. */
export function buildCsvProfile(lines: readonly string[]): CsvProfile | undefined {
  const nonEmptyLines = lines.filter((l) => l.trim().length > 0);
  if (nonEmptyLines.length === 0) return undefined;
  const separator = detectCsvSeparator(nonEmptyLines);
  const header = splitCsvFields(nonEmptyLines[0]!, separator).map((h, i) => h || `Column ${i + 1}`);
  const dataLines = nonEmptyLines.slice(1);
  const columnCount = header.length;

  const states = header.map((name) => ({
    name,
    nonEmpty: 0,
    numbers: 0,
    dates: 0,
    booleans: 0,
    distinct: new Set<string>(),
    samples: [] as string[],
    minNum: undefined as number | undefined,
    maxNum: undefined as number | undefined,
    minStr: undefined as string | undefined,
    maxStr: undefined as string | undefined,
  }));

  const maxSampledRows = Math.min(dataLines.length, 5_000);
  for (let r = 0; r < maxSampledRows; r++) {
    const cells = splitCsvFields(dataLines[r]!, separator);
    for (let c = 0; c < columnCount; c++) {
      const val = (cells[c] ?? "").trim();
      if (!val) continue;
      const st = states[c]!;
      st.nonEmpty++;
      if (st.distinct.size < 2_000) st.distinct.add(val);
      if (st.samples.length < 3 && !st.samples.includes(val)) st.samples.push(sliceWhole(val, 40));
      if (NUM_VALUE.test(val)) {
        const num = parseNumericCell(val);
        if (num !== undefined) {
          st.numbers++;
          st.minNum = st.minNum === undefined ? num : Math.min(st.minNum, num);
          st.maxNum = st.maxNum === undefined ? num : Math.max(st.maxNum, num);
        }
      } else if (ISO_DATE_VALUE.test(val)) {
        st.dates++;
        st.minStr = st.minStr === undefined || val < st.minStr ? val : st.minStr;
        st.maxStr = st.maxStr === undefined || val > st.maxStr ? val : st.maxStr;
      } else if (BOOL_VALUE.test(val)) {
        st.booleans++;
      }
    }
  }

  const columns: CsvColumnProfile[] = states.map((st) => {
    let type: CsvColumnProfile["type"] = "string";
    if (st.nonEmpty === 0) type = "empty";
    else if (st.numbers / st.nonEmpty >= 0.85) type = "number";
    else if (st.dates / st.nonEmpty >= 0.85) type = "date";
    else if (st.booleans / st.nonEmpty >= 0.85) type = "boolean";

    const col: CsvColumnProfile = {
      name: st.name,
      type,
      nonEmpty: st.nonEmpty,
      distinctEstimate: st.distinct.size,
      samples: st.samples,
    };
    if (type === "number" && st.minNum !== undefined && st.maxNum !== undefined) {
      col.min = st.minNum;
      col.max = st.maxNum;
    } else if (type === "date" && st.minStr !== undefined && st.maxStr !== undefined) {
      col.min = st.minStr;
      col.max = st.maxStr;
    }
    return col;
  });

  return {
    separator,
    rowCount: dataLines.length,
    columnCount,
    columns,
  };
}
