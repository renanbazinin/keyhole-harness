// The table reader that aggregate_table and the table profiles share: the records of a CSV file, and
// the rows of pipe tables (Markdown tables, and spreadsheets laid out as them). Both read a file the
// same way, so a profile's columns, values and row counts are what aggregate_table finds.
import { composed, foldCase, sliceWhole, splitLines } from "../core/text-utils.js";
import { DocumentTextError } from "./errors.js";
import type { CsvColumnProfile, DocumentMeta, StoredDocument, TableProfile } from "./types.js";

const MAX_COLUMNS = 1_024;
const MAX_RECORD_LINES = 1_000;
const MAX_VALUE = 500;
/** A cell that stands for no value, as accounting formats write an empty amount. */
const PLACEHOLDER = /^(?:-+|–|—|n\/?a)$/i;
const MAX_SAMPLE = 40;
/** How long a column name is in a list of columns in an error. */
const LISTED_NAME = 80;
/** A name this long that starts one column's name is that column: a long name cut, as a card or an
 *  error lists it, copied without its "…". */
const CUT_NAME_START = 40;
/** A column's distinct values are counted exactly up to this many. */
export const MAX_DISTINCT_COUNTED = 2_000;
/** A profile lists a column's values when it has at most this many, */
export const MAX_LISTED_VALUES = 50;
/** in at most this many characters. */
export const MAX_LISTED_CHARACTERS = 2_000;
/** A file keeps the profiles of its first this many pipe tables; DocumentMeta.tableCount counts the rest. */
export const MAX_TABLE_PROFILES = 10;

/** A separator row anywhere in a table: cells of three or more dashes. */
const SEPARATOR_ROW = /^\|(?:\s*:?-{3,}:?\s*\|)+\s*$/;
/** The row under a table's header may have cells of one dash or two, as Markdown allows. */
const DELIMITER_ROW = /^\|(?:\s*:?-+:?\s*\|)+\s*$/;
const PLAIN_NUMBER = /^-?\d+(?:\.\d+)?$/;
/** A character no number has, once currency codes are left aside. */
const NOT_IN_NUMBERS = /[^\d\s.,'()+\-$€£¥₪₹%e]/i;
const CURRENCY_CODE = /USD|EUR|GBP|ILS|NIS|ש"ח|ש״ח/i;
const ISO_DATE_VALUE = /^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?/;
const BOOL_VALUE = /^(?:true|false|yes|no)$/i;

/** The key cells are compared, grouped and counted by: spaces collapsed, composed, case folded. */
export const valueKey = (value: string): string =>
  sliceWhole(foldCase(composed(value.replace(/\s+/g, " ").trim())), MAX_VALUE);

/** A cell as a number, the way aggregate_table reads it: currency signs, thousands separators,
 *  decimal commas and (negative) amounts. */
export function parseNumber(raw: string): number | undefined {
  let text = raw.trim();
  if (!text || text.length > 64) return undefined;
  // Fast paths, with the same results: plain numbers, and text no number can be.
  if (PLAIN_NUMBER.test(text)) return Number(text);
  if (!/\d/.test(text) || (NOT_IN_NUMBERS.test(text) && !CURRENCY_CODE.test(text))) return undefined;
  let negative = false;
  if (/^\(.*\)$/.test(text)) {
    negative = true;
    text = text.slice(1, -1).trim();
  }
  text = text
    .replace(/^[-+]?\s*(?:[$€£¥₪₹]|USD|EUR|GBP|ILS|NIS|ש"ח|ש״ח)\s*/i, (found) =>
      found.trim().startsWith("-") ? "-" : "",
    )
    .replace(/\s*(?:[$€£¥₪₹%]|USD|EUR|GBP|ILS|NIS|ש"ח|ש״ח)$/i, "");
  if (text.startsWith("-")) {
    negative = true;
    text = text.slice(1).trim();
  } else if (text.startsWith("+")) {
    text = text.slice(1).trim();
  }
  // Numbers grouped in thousands never start with 0, so "0,250" has a decimal comma.
  if (/[\s']/.test(text)) {
    if (!/^[1-9]\d{0,2}(?:[\s']\d{3})+(?:[.,]\d+)?$/.test(text)) return undefined;
    text = text.replace(/[\s']/g, "");
  }
  if (/^[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?$/.test(text)) text = text.replace(/,/g, "");
  else if (/^[1-9]\d{0,2}(?:\.\d{3})+,\d+$/.test(text)) text = text.replace(/\./g, "").replace(",", ".");
  else if (/^\d+,\d+$/.test(text)) text = text.replace(",", ".");
  if (!/^(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?$/i.test(text)) return undefined;
  const value = Number(text);
  return Number.isFinite(value) ? (negative ? -value : value) : undefined;
}

export function pipeCells(line: string): string[] {
  const body = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  const cells: string[] = [];
  let current = "";
  for (let at = 0; at < body.length; at++) {
    const character = body[at]!;
    if (character === "\\" && body[at + 1] === "|") {
      current += "|";
      at++;
    } else if (character === "|") {
      cells.push(current.trim());
      current = "";
      if (cells.length >= MAX_COLUMNS) return cells;
    } else {
      current += character;
    }
  }
  cells.push(current.trim());
  return cells;
}

/** Whether a line is a pipe-table row: trimmed, it starts and ends with "|". */
export function isPipeRow(line: string): boolean {
  if (!line.includes("|")) return false;
  const trimmed = line.trim();
  return trimmed.length > 1 && trimmed.startsWith("|") && trimmed.endsWith("|");
}

/** Whether a text has a line that is a pipe-table row (isPipeRow). Only the lines that start with
 *  "|", after spaces, are read whole. */
export function hasPipeRow(text: string): boolean {
  if (!text.includes("|")) return false;
  for (let start = 0; start < text.length; ) {
    const found = text.indexOf("\n", start);
    const end = found === -1 ? text.length : found;
    let at = start;
    while (at < end && (text[at] === " " || text[at] === "\t")) at++;
    if (text[at] === "|" && at < end && isPipeRow(text.slice(at, end))) return true;
    start = end + 1;
  }
  return false;
}

function splitCsvLine(
  line: string,
  separator: string,
  carry?: { fields: string[]; field: string },
): { fields: string[]; open: boolean; field: string } {
  // No quote: the same fields as the loop below, faster.
  if (!carry && !line.includes("\"")) {
    const parts = line.split(separator);
    return { fields: (parts.length > MAX_COLUMNS ? parts.slice(0, MAX_COLUMNS) : parts).map((part) => part.trim()), open: false, field: "" };
  }
  const fields = carry ? [...carry.fields] : [];
  let field = carry ? `${carry.field}\n` : "";
  let quoted = carry !== undefined;
  for (let at = 0; at < line.length; at++) {
    const character = line[at]!;
    if (quoted) {
      if (character === "\"") {
        if (line[at + 1] === "\"") {
          field += "\"";
          at++;
        } else {
          quoted = false;
        }
      } else {
        field += character;
      }
    } else if (character === "\"" && field.trim() === "") {
      quoted = true;
      field = "";
    } else if (character === separator) {
      fields.push(field.trim());
      field = "";
      if (fields.length >= MAX_COLUMNS) return { fields, open: false, field: "" };
    } else {
      field += character;
    }
  }
  if (quoted) return { fields, open: true, field };
  fields.push(field.trim());
  return { fields, open: false, field: "" };
}

function mode(values: number[]): number {
  const counts = new Map<number, number>();
  let best = values[0]!;
  for (const value of values) {
    const count = (counts.get(value) ?? 0) + 1;
    counts.set(value, count);
    if (count > (counts.get(best) ?? 0)) best = value;
  }
  return best;
}

export function csvSeparator(lines: string[]): string {
  let best = ",";
  let bestScore = -1;
  for (const separator of [",", ";", "\t", "|"]) {
    const counts = lines
      .map((line) => splitCsvLine(line, separator).fields.length - 1)
      .filter((count) => count > 0);
    if (counts.length === 0) continue;
    const common = mode(counts);
    const score = counts.filter((count) => count === common).length * 1_000 + common;
    if (score > bestScore) {
      best = separator;
      bestScore = score;
    }
  }
  return best;
}

/**
 * The lines of a text as its file had them. Ingest cuts a line over 2,000 characters into pieces, and
 * `continued` (DocumentMeta.lineSplits) numbers the pieces after the first: they are joined again,
 * at the line of the first piece.
 */
export function* fileLines(lines: readonly string[], continued?: readonly number[]): Generator<{ text: string; line: number }> {
  const pieces = continued && continued.length > 0 ? new Set(continued) : undefined;
  for (let i = 0; i < lines.length; i++) {
    const line = i + 1;
    let text = lines[i]!;
    if (pieces) while (i + 1 < lines.length && pieces.has(i + 2)) text += lines[++i]!;
    yield { text, line };
  }
}

/** The separator of a CSV text: the one that splits its first 15 lines most evenly. */
export function csvSeparatorOf(lines: readonly string[], continued?: readonly number[]): string {
  const first: string[] = [];
  for (const { text } of fileLines(lines, continued)) {
    if (first.length === 15) break;
    if (text.trim()) first.push(text);
  }
  return csvSeparator(first);
}

/** A record of a table: the table's number, the line the record starts on, and its cells. */
export type TableRecord = { table: number; line: number; cells: string[] };

/** The records of a CSV text, all in table 1. Blank lines are skipped. A quoted field may run over
 *  lines; a record longer than 1,000 lines is dropped. A line ingest cut is read whole (`continued`). */
export function* csvRecords(
  lines: readonly string[],
  separator = csvSeparatorOf(lines),
  continued?: readonly number[],
): Generator<TableRecord> {
  let open: { fields: string[]; field: string; line: number; lines: number } | undefined;
  for (const { text, line: at } of fileLines(lines, continued)) {
    if (!open && !text.trim()) continue;
    const parsed = splitCsvLine(text, separator, open);
    if (parsed.open) {
      if (!open) open = { fields: parsed.fields, field: parsed.field, line: at, lines: 1 };
      else if (open.lines < MAX_RECORD_LINES) {
        open.fields = parsed.fields;
        open.field = parsed.field;
        open.lines++;
      } else {
        open = undefined;
      }
      continue;
    }
    const line = open ? open.line : at;
    open = undefined;
    yield { table: 1, line, cells: parsed.fields };
  }
}

/** The rows of a text's pipe tables. A table is a run of pipe-row lines, numbered from 1; separator
 *  rows ("| --- |", or "|-|" under the header) are skipped. A line ingest cut is read whole (`continued`). */
export function* pipeRows(lines: readonly string[], continued?: readonly number[]): Generator<TableRecord> {
  let table = 0;
  let row = 0;
  for (const { text, line } of fileLines(lines, continued)) {
    if (!isPipeRow(text)) {
      row = 0;
      continue;
    }
    if (row === 0) table++;
    row++;
    const trimmed = text.trim();
    if (SEPARATOR_ROW.test(trimmed) || (row === 2 && DELIMITER_ROW.test(trimmed))) continue;
    yield { table, line, cells: pipeCells(trimmed) };
  }
}

/** The column names of a header row: an empty cell is named by its place. */
export const headerNames = (cells: readonly string[]): string[] =>
  cells.map((cell, index) => cell || `Column ${index + 1}`);

/** A text cut to `most` characters, and ending in "…" when it is cut. */
export const cutText = (text: string, most: number): string => (text.length > most ? `${sliceWhole(text, most)}…` : text);

/** A column name for a list in an error: quoted, and cut with "…" when long. */
export const listedName = (name: string): string => JSON.stringify(cutText(name, LISTED_NAME));

/** Whether a row repeats the header, cell by cell (`headerKeys` are its cells' value keys). A header
 *  of one empty cell repeats in no row. */
export const repeatsHeader = (cells: readonly string[], headerKeys: readonly string[]): boolean =>
  (headerKeys.length > 1 || headerKeys[0] !== "") &&
  cells.length === headerKeys.length &&
  cells.every((cell, index) => valueKey(cell) === headerKeys[index]);

export type DatePart = "year" | "month" | "day";

/** A column a request names: by its name, its letter (A, B, …) or its place (1, 2, …). */
export type ColumnRef = { index: number; name: string; datePart?: DatePart; byLetter?: boolean };

export function letterNumber(name: string): number | undefined {
  if (!/^[A-Z]{1,3}$/i.test(name)) return undefined;
  let number = 0;
  for (const letter of name.toUpperCase()) number = number * 26 + letter.charCodeAt(0) - 64;
  return number;
}

/**
 * The column of `header` that `given` names: its name (matched by valueKey), else its letter, else
 * its place, else the start of one column's name followed by "…", or of 40 characters or more (a
 * long name as it is listed). A ":year", ":month" or ":day" ending picks a part of a date. Throws,
 * listing the columns, when none matches.
 */
export function resolveColumn(header: readonly string[], given: string): ColumnRef {
  let name = given.trim();
  let datePart: DatePart | undefined;
  const part = /:(year|month|day)$/i.exec(name);
  if (part) {
    datePart = part[1]!.toLowerCase() as DatePart;
    name = name.slice(0, part.index).trim();
  }
  const wanted = valueKey(name);
  let index = header.findIndex((column) => valueKey(column) === wanted);
  let byLetter = false;
  if (index === -1) {
    const number = letterNumber(name);
    if (number !== undefined && number <= header.length) {
      index = number - 1;
      byLetter = true;
    }
  }
  if (index === -1 && /^\d+$/.test(name) && Number(name) >= 1 && Number(name) <= header.length) {
    index = Number(name) - 1;
  }
  // A long name as a card or an error lists it: its start, then "…" (or copied without it).
  const cut = /(?:…|\.\.\.)$/.test(name);
  const start = cut || name.length >= CUT_NAME_START ? valueKey(name.replace(/(?:…|\.\.\.)$/, "")) : "";
  if (index === -1 && start) {
    const starting = header.flatMap((column, at) => (valueKey(column).startsWith(start) ? [at] : []));
    if (starting.length === 1) index = starting[0]!;
  }
  if (index === -1) {
    const listed = header.slice(0, 40).map(listedName).join(", ");
    throw new DocumentTextError(
      `No column ${JSON.stringify(sliceWhole(name, 80))} in this table. Its columns are: ${listed}${header.length > 40 ? ", …" : ""}.`,
      `No such column in this table (${header.length} columns).`,
    );
  }
  return {
    index,
    name: header[index]!,
    ...(datePart ? { datePart } : {}),
    ...(byLetter ? { byLetter } : {}),
  };
}

/** What a cell is: its number, a date, a yes/no word, or text. */
function cellKind(value: string): number | "date" | "boolean" | "text" {
  const number = parseNumber(value);
  if (number !== undefined) return number;
  if (ISO_DATE_VALUE.test(value)) return "date";
  return BOOL_VALUE.test(value) ? "boolean" : "text";
}

/** The facts of one column, gathered row by row. */
class ColumnFacts {
  private nonEmpty = 0;
  /** Cells that stand for no value ("-", "n/a"): they do not count against the column's type. */
  private placeholders = 0;
  private numbers = 0;
  private dates = 0;
  private booleans = 0;
  private readonly keys = new Set<string>();
  /** The kind of each cell text met (up to 2,000 of them): a repeated text is neither read nor counted again. */
  private readonly kinds = new Map<string, ReturnType<typeof cellKind>>();
  private capped = false;
  private values: string[] | undefined = [];
  private characters = 0;
  private readonly samples: string[] = [];
  private minNumber: number | undefined;
  private maxNumber: number | undefined;
  private minDate: string | undefined;
  private maxDate: string | undefined;

  constructor(private readonly name: string) {}

  add(cell: string): void {
    const value = cell.trim();
    if (!value) return;
    this.nonEmpty++;
    if (PLACEHOLDER.test(value)) this.placeholders++;
    let kind = this.kinds.get(value);
    if (kind === undefined) {
      kind = cellKind(value);
      if (this.kinds.size < MAX_DISTINCT_COUNTED) this.kinds.set(value, kind);
      if (!this.capped) this.count(value);
    }
    if (this.samples.length < 3) {
      // A long sample is cut, and marked so: it is not a whole value.
      const sample = cutText(value, MAX_SAMPLE);
      if (!this.samples.includes(sample)) this.samples.push(sample);
    }
    if (typeof kind === "number") {
      this.numbers++;
      if (this.minNumber === undefined || kind < this.minNumber) this.minNumber = kind;
      if (this.maxNumber === undefined || kind > this.maxNumber) this.maxNumber = kind;
    } else if (kind === "date") {
      this.dates++;
      if (this.minDate === undefined || value < this.minDate) this.minDate = value;
      if (this.maxDate === undefined || value > this.maxDate) this.maxDate = value;
    } else if (kind === "boolean") {
      this.booleans++;
    }
  }

  /** Counts a cell text's value, and lists it while the list is short: its first text, in file order. */
  private count(value: string): void {
    const key = valueKey(value);
    if (this.keys.has(key)) return;
    if (this.keys.size >= MAX_DISTINCT_COUNTED) {
      this.capped = true;
      this.values = undefined;
      return;
    }
    this.keys.add(key);
    if (!this.values) return;
    this.characters += value.length;
    if (this.values.length >= MAX_LISTED_VALUES || this.characters > MAX_LISTED_CHARACTERS) this.values = undefined;
    else this.values.push(value);
  }

  profile(): CsvColumnProfile {
    let type: CsvColumnProfile["type"] = "string";
    const counted = this.nonEmpty - this.placeholders;
    if (this.nonEmpty === 0) type = "empty";
    else if (counted === 0) type = "string";
    else if (this.numbers / counted >= 0.85) type = "number";
    else if (this.dates / counted >= 0.85) type = "date";
    else if (this.booleans / counted >= 0.85) type = "boolean";
    const column: CsvColumnProfile = {
      name: this.name,
      type,
      nonEmpty: this.nonEmpty,
      distinctEstimate: this.keys.size,
      samples: this.samples,
    };
    if (type === "number" && this.minNumber !== undefined && this.maxNumber !== undefined) {
      column.min = this.minNumber;
      column.max = this.maxNumber;
    } else if (type === "date" && this.minDate !== undefined && this.maxDate !== undefined) {
      column.min = this.minDate;
      column.max = this.maxDate;
    }
    if (this.capped) column.distinctCapped = true;
    if (this.values) column.values = this.values;
    return column;
  }
}

/**
 * Profiles the tables of `records`, as aggregate_table reads them with its default of one header
 * row: a table's first record is its header, and a row that repeats the header is skipped. Once
 * `most` tables with rows are profiled, the later ones are only counted: `count` is how many tables
 * have rows.
 */
export function profileTables(
  records: Iterable<TableRecord>,
  most = Number.POSITIVE_INFINITY,
): { tables: TableProfile[]; count: number } {
  const tables: TableProfile[] = [];
  let count = 0;
  let profiled = 0;
  let current:
    | { table: number; line: number; lastLine: number; keys: string[]; rows: number; columns?: ColumnFacts[] }
    | undefined;
  const finish = () => {
    if (!current) return;
    const { table, line, lastLine, rows, columns } = current;
    if (rows > 0) count++;
    if (!columns) return;
    if (rows > 0) profiled++;
    tables.push({ table, line, lastLine, rows, columns: columns.map((column) => column.profile()) });
  };
  for (const record of records) {
    if (record.table !== current?.table) {
      finish();
      current = {
        table: record.table,
        line: record.line,
        lastLine: record.line,
        keys: record.cells.map(valueKey),
        rows: 0,
        ...(profiled < most ? { columns: headerNames(record.cells).map((name) => new ColumnFacts(name)) } : {}),
      };
      continue;
    }
    // A table only counted needs one row.
    if (!current.columns && current.rows > 0) continue;
    current.lastLine = record.line;
    if (repeatsHeader(record.cells, current.keys)) continue;
    current.rows++;
    const columns = current.columns;
    if (columns) for (let index = 0; index < columns.length; index++) columns[index]!.add(record.cells[index] ?? "");
  }
  finish();
  return { tables, count };
}

/**
 * The pipe tables of a text that is not a CSV, each with at least one row: the first 10 profiled,
 * and how many there are. A line ingest cut is read whole (`continued`, DocumentMeta.lineSplits).
 */
export function buildTableProfiles(
  lines: readonly string[],
  continued?: readonly number[],
): { tables: TableProfile[]; count: number } {
  const { tables, count } = profileTables(pipeRows(lines, continued), MAX_TABLE_PROFILES);
  return { tables: tables.filter((table) => table.rows > 0), count };
}

/** Whether a file has a table: a CSV profile, or a pipe table with rows. aggregate_table is offered for it. */
export function hasTable(meta: Pick<DocumentMeta, "csvProfile" | "tables">): boolean {
  return meta.csvProfile !== undefined || (meta.tables?.length ?? 0) > 0;
}

/**
 * Whether a file is a table, not text with tables in it: a CSV, or a file whose pipe-table rows
 * (separator rows too) are at least half of its non-empty lines.
 */
export function isTable(document: Pick<StoredDocument, "meta" | "text">): boolean {
  if (document.meta.csvProfile) return true;
  if (!document.meta.tables?.length) return false;
  let filled = 0;
  let piped = 0;
  for (const { text } of fileLines(splitLines(document.text), document.meta.lineSplits)) {
    if (!text.trim()) continue;
    filled++;
    if (isPipeRow(text)) piped++;
  }
  return piped * 2 >= filled;
}
