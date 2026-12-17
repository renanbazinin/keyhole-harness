// The form of a skill for tables (table-number): the tables of the question's files, a form whose
// choices are their real columns and values, the check of every answer against them, and the
// aggregate_table call the answers make. Code reads and checks; the model only picks.
import type { Form, FormAnswers, FormCheck, FormField, FormMiss } from "../../core/forms.js";
import { splitLines } from "../../core/text-utils.js";
import type { ToolCall } from "../../core/types.js";
import { csvRecords, cutText, isTable, parseNumber, pipeCells, pipeRows, repeatsHeader, resolveColumn, valueKey } from "../tables.js";
import type { CsvColumnProfile, Skill, SkillField, StoredDocument } from "../types.js";

/** A form offers at most this many tables. */
const MAX_FORM_TABLES = 5;
/** A reply may have this many filter lines. */
const FILTER_LINES = 3;
/** How long a column name or a value is in a form. */
const NAME_CHARACTERS = 80;
/** A note offers at most this many choices for a refused answer, in at most this many characters. */
const MAX_CHOICES = 8;
const CHOICE_CHARACTERS = 240;
/** The lists of the form, from whole to short, until the form fits: columns per table, values per column. */
const CUTS: ReadonlyArray<readonly [number, number]> = [
  [40, Number.POSITIVE_INFINITY],
  [40, 20],
  [40, 10],
  [40, 5],
  [40, 0],
  [20, 0],
  [10, 0],
];
/** The operations that need a column, and their metric in aggregate_table. */
const METRICS: Readonly<Record<string, string>> = { sum: "sum", average: "avg", min: "min", max: "max" };
/** The name of the field the form adds when the files have several tables. */
const TABLE_FIELD = "table";
/** A filter written with its column, and how it compares: "region = Europe", "region: Europe". */
const PAIR = /^(.+?)\s*(!=|<>|<=|>=|==|=|:|<|>)\s*(.+)$/;
/** The ways of a pair that keep the rows with one value. */
const EQUALS = new Set(["=", "==", ":"]);
const ISO_DATE = /^\d{4}-\d{2}-\d{2}/;
/** The first cell of a closing total row, its markup aside: "Total", "Grand total", "סה"כ". */
const TOTAL_WORD = /^(?:grand )?(?:total|totals|sum)$|^סה["״]?כ$|^סך הכו?ל$|^итого$|^всего$|^الإجمالي$|^المجموع$/u;

/** A table a form offers: a CSV file, or a pipe table of a file that is a table. */
export type FormTable = {
  document: StoredDocument;
  /** Its number among the file's pipe tables, as aggregate_table counts them; 1 for a CSV. */
  table: number;
  /** Whether a call names the table: the file has several, or this one is not its first. */
  named: boolean;
  /** How the form names it: the file's name, with the table's number in a file that has several. */
  label: string;
  columns: readonly CsvColumnProfile[];
  /** The column names, as aggregate_table reads the header. */
  header: string[];
  /** The line of a pipe table's last row. */
  lastLine?: number;
};

/** The tables of the files that are tables (isTable): the first 5. */
export function formTables(documents: readonly StoredDocument[]): FormTable[] {
  const tables: FormTable[] = [];
  for (const document of documents) {
    if (!isTable(document)) continue;
    const { meta } = document;
    if (meta.csvProfile) {
      const { columns } = meta.csvProfile;
      tables.push({ document, table: 1, named: false, label: meta.name, columns, header: columns.map((column) => column.name) });
      continue;
    }
    const profiles = meta.tables ?? [];
    const several = (meta.tableCount ?? profiles.length) > 1;
    for (const profile of profiles) {
      tables.push({
        document,
        table: profile.table,
        named: several || profile.table !== 1,
        label: several ? `${meta.name} table ${profile.table}` : meta.name,
        columns: profile.columns,
        header: profile.columns.map((column) => column.name),
        lastLine: profile.lastLine,
      });
    }
  }
  return tables.slice(0, MAX_FORM_TABLES);
}

/** The fields of a table skill's ask, by what they are for. */
type Roles = {
  operation: { name: string; choices: string[] };
  column?: string;
  values?: string;
  groups?: string;
};

function rolesOf(skill: Skill): { roles: Roles; fields: SkillField[] } {
  const ask = skill.steps.find((step) => step.kind === "ask");
  if (!ask || ask.kind !== "ask") throw new Error(`The skill "${skill.name}" has no ask step.`);
  const list = ask.fields.find((field): field is { name: string; choices: string[] } => "choices" in field);
  if (!list) throw new Error(`The skill "${skill.name}" has no list of operations.`);
  const named = (source: string) => ask.fields.find((field) => "source" in field && field.source === source)?.name;
  const roles: Roles = { operation: list };
  const column = named("table-columns");
  const values = named("table-values");
  const groups = named("table-groups");
  if (column) roles.column = column;
  if (values) roles.values = values;
  if (groups) roles.groups = groups;
  return { roles, fields: ask.fields };
}

/** Separators at the ends of an answer, and the spaces next to them: no part of it ("count :" is count). */
const EDGES = /^[\s:;,.!?]+|[\s:;,.!?]+$/g;

/** An answer without the separators at its ends. */
const edgeless = (answer: string): string => answer.replace(EDGES, "");

/** How an answer is compared with the none words: without its edges. An answer of separators only is
 *  compared as today, without a final "." or "!": "?" is no none word, and may be a value. */
const noneKey = (answer: string): string => valueKey(edgeless(answer) || answer.replace(/[.!]+$/, ""));

/** An answer that means nothing picked: none, a dash, n/a, the separators at its ends aside. */
const isNone = (answer: string | undefined): boolean => {
  if (answer === undefined) return true;
  const key = noneKey(answer);
  return key === "" || key === "none" || key === "-" || key === "n/a";
};

/** An answer as written, and without the punctuation a sentence ends with: as the check read it before
 *  the separators at an answer's ends were left out. */
function writtenVariants(answer: string): string[] {
  const text = answer.trim();
  const bare = text.replace(/[.,;!?]+$/, "").trim();
  return bare && bare !== text ? [text, bare] : [text];
}

/** An answer as written, without the punctuation a sentence ends with, and without its edges. */
function variants(answer: string): string[] {
  const written = writtenVariants(answer);
  const bare = edgeless(answer.trim());
  return bare && !written.includes(bare) ? [...written, bare] : written;
}

/** Where an answer that is no choice as written is split into parts: ":", ";", "|", ", " and a dash
 *  with spaces around it. */
const PART_SEPARATORS = /[:;|]|,\s+|\s+[-–—]\s+/g;

/** A part's text: without its edges and the quotes around it. */
const partText = (text: string): string => edgeless(text).replace(/^(["'“])(.*)(["'”])$/, "$2").trim();

/**
 * The parts of an answer, between its separators: their texts ("count: none" is "count" and "none"),
 * and `run`, the text of the parts from `first` to `last` as written, with the separators between
 * them ("9:15", "Pro - Annual").
 */
function piecesOf(answer: string): { texts: string[]; run: (first: number, last: number) => string } {
  const source = answer.trim().replace(/^\[(.*)\]$/, "$1");
  const spans: Array<[number, number]> = [];
  let from = 0;
  for (const found of source.matchAll(PART_SEPARATORS)) {
    spans.push([from, found.index]);
    from = found.index + found[0].length;
  }
  spans.push([from, source.length]);
  const kept = spans.filter(([start, end]) => partText(source.slice(start, end)) !== "");
  return {
    texts: kept.map(([start, end]) => partText(source.slice(start, end))),
    run: (first, last) => partText(source.slice(kept[first]![0], kept[last]![1])),
  };
}

/** The parts of an answer, each without its edges and the quotes around it. */
const answerParts = (answer: string): string[] => piecesOf(answer).texts;

/** Every run of an answer's parts, as written: each part, and the parts it starts with the separators
 *  between them. */
function runsOf(answer: string): string[] {
  const { texts, run } = piecesOf(answer);
  return texts.flatMap((_, first) => texts.slice(first).map((__, after) => run(first, first + after)));
}

/** A pattern that finds `key` as whole words: where it starts and where it ends, the text ends or has a
 *  character that is not a letter or a digit. */
const wholeWords = (key: string): RegExp =>
  new RegExp(`(?:^|[^\\p{L}\\p{N}])${key.replace(/[.*+?^${}()|[\]\\/]/g, "\\$&")}(?:$|[^\\p{L}\\p{N}])`, "u");

/** A text on one line: line breaks and runs of spaces become one space. */
const flat = (text: string): string => text.replace(/[\s\u0000-\u001f]+/g, " ").trim();

/** A column's name or a value for a form or a note: on one line, and cut when long. */
const shown = (text: string): string => cutText(flat(text), NAME_CHARACTERS);

/** Whether a cell is the filter value, as aggregate_table's "=" compares: as numbers when both are, else by valueKey. */
function sameValue(cell: string, key: string, number: number | undefined): boolean {
  const cellNumber = parseNumber(cell);
  if (number !== undefined && cellNumber !== undefined) return cellNumber === number;
  return key !== "" && valueKey(cell) === key;
}

/** The rows of a table, as aggregate_table reads them with its one header row. */
function* rowsOf(table: FormTable): Generator<string[]> {
  const { document } = table;
  const lines = splitLines(document.text);
  const continued = document.meta.lineSplits;
  const csv = document.meta.csvProfile;
  const records = csv ? csvRecords(lines, csv.separator, continued) : pipeRows(lines, continued);
  let headerKeys: string[] | undefined;
  for (const record of records) {
    if (record.table < table.table) continue;
    if (record.table > table.table) break;
    if (!headerKeys) {
      headerKeys = record.cells.map(valueKey);
      continue;
    }
    if (!repeatsHeader(record.cells, headerKeys)) yield record.cells;
  }
}

/** Matches of an answer among a table's cells: the cell text of each column that has it exactly,
 *  and cells that contain it, or that it contains. */
type Found = { exact: Map<number, string>; close: string[] };

/** What a read of the rows found for an answer, in the columns without a full value list: the cell of
 *  each column that has it, and by column the cells that contain it, the cells it contains, and the
 *  cells that hold it as whole words. */
type Scanned = {
  exact: Map<number, string>;
  containing: Map<number, string[]>;
  contained: Map<number, string[]>;
  holding: Map<number, string[]>;
};

/** Whether `key` is close to a cell's key: the cell contains it, or it contains the cell. */
function closeness(cellKey: string, key: string): "containing" | "contained" | undefined {
  if (!cellKey || !key || cellKey === key) return undefined;
  if (cellKey.includes(key)) return "containing";
  return cellKey.length >= 3 && key.includes(cellKey) ? "contained" : undefined;
}

/**
 * Finds answers in tables: in the full value lists of the profile, and in the rows for the columns
 * without one. The rows are read once for all the answers of a check, and what they gave is kept for
 * the question.
 */
function valueFinder() {
  const scans = new Map<FormTable, Map<string, Scanned>>();

  /** The columns without a full value list that may hold an answer: text columns, and number or
   *  date columns for an answer that is a number or a date. */
  const scannable = (table: FormTable, answer: string): number[] =>
    table.columns.flatMap((column, index) => {
      if (column.values) return [];
      if (column.type === "string" || column.type === "boolean") return [index];
      if (column.type === "number" && parseNumber(answer) !== undefined) return [index];
      return column.type === "date" && ISO_DATE.test(answer) ? [index] : [];
    });

  /** Reads the rows once for the answers not looked for yet. */
  const scan = (table: FormTable, answers: readonly string[]): void => {
    let cache = scans.get(table);
    if (!cache) scans.set(table, (cache = new Map()));
    const looks: Array<{ answer: string; key: string; words: RegExp; number: number | undefined; columns: Set<number>; found: Scanned }> = [];
    for (const raw of answers) {
      const answer = raw.trim();
      if (!answer || cache.has(answer)) continue;
      const found: Scanned = { exact: new Map(), containing: new Map(), contained: new Map(), holding: new Map() };
      cache.set(answer, found);
      const columns = scannable(table, answer);
      const key = valueKey(answer);
      if (columns.length > 0) looks.push({ answer, key, words: wholeWords(key), number: parseNumber(answer), columns: new Set(columns), found });
    }
    if (looks.length === 0) return;
    const columns = [...new Set(looks.flatMap((look) => [...look.columns]))];
    const numbers = looks.some((look) => look.number !== undefined);
    for (const cells of rowsOf(table)) {
      for (const index of columns) {
        const cell = (cells[index] ?? "").trim();
        if (!cell) continue;
        const cellKey = valueKey(cell);
        const cellNumber = numbers ? parseNumber(cell) : undefined;
        for (const look of looks) {
          if (!look.columns.has(index)) continue;
          const same = look.number !== undefined && cellNumber !== undefined ? cellNumber === look.number : look.key !== "" && cellKey === look.key;
          if (same) {
            if (!look.found.exact.has(index)) look.found.exact.set(index, cell);
            continue;
          }
          const kind = closeness(cellKey, look.key);
          if (!kind) continue;
          const kinds = kind === "containing" && look.words.test(cellKey) ? (["containing", "holding"] as const) : [kind];
          for (const each of kinds) {
            const list = look.found[each].get(index) ?? [];
            if (list.length < MAX_CHOICES && !list.some((item) => valueKey(item) === cellKey)) list.push(cell);
            look.found[each].set(index, list);
          }
        }
      }
    }
  };

  /** Looks for `answer` in the columns `indexes`: in their full value lists, and in the rows of the
   *  others. An answer that ends in "…", as a form cuts a long value, is the start of a listed value. */
  const find = (table: FormTable, answer: string, indexes: readonly number[]): Found => {
    const key = valueKey(answer);
    const number = parseNumber(answer);
    const cut = /(?:…|\.\.\.)$/.test(answer.trim()) ? valueKey(answer.trim().replace(/(?:…|\.\.\.)$/, "")) : "";
    const exact = new Map<number, string>();
    const containing = new Map<string, string>();
    const contained = new Map<string, string>();
    const note = (cell: string) => {
      const cellKey = valueKey(cell);
      const kind = closeness(cellKey, key);
      const into = kind === "containing" ? containing : kind === "contained" ? contained : undefined;
      if (into && into.size < MAX_CHOICES) into.set(cellKey, cell.trim());
    };
    const unlisted: number[] = [];
    for (const index of indexes) {
      const values = table.columns[index]?.values;
      if (!values) {
        unlisted.push(index);
        continue;
      }
      const starting: string[] = [];
      for (const value of values) {
        if (sameValue(value, key, number)) {
          if (!exact.has(index)) exact.set(index, value);
          continue;
        }
        note(value);
        if (cut && valueKey(value).startsWith(cut)) starting.push(value);
      }
      if (!exact.has(index) && starting.length === 1) exact.set(index, starting[0]!);
    }
    if (unlisted.length > 0) {
      scan(table, [answer]);
      const scanned = scans.get(table)!.get(answer.trim());
      for (const index of unlisted) {
        const cell = scanned?.exact.get(index);
        if (cell !== undefined) exact.set(index, cell);
        for (const item of scanned?.containing.get(index) ?? []) if (containing.size < MAX_CHOICES) containing.set(valueKey(item), item);
        for (const item of scanned?.contained.get(index) ?? []) if (contained.size < MAX_CHOICES) contained.set(valueKey(item), item);
      }
    }
    return { exact, close: [...containing.values(), ...contained.values()] };
  };

  /** The values that hold an answer as whole words, each once by valueKey with the columns that have
   *  it: in the full value lists, and in the cells of the text columns without one. */
  const holders = (table: FormTable, answer: string): Array<{ value: string; columns: number[] }> => {
    const key = valueKey(answer);
    const found = new Map<string, { value: string; columns: number[] }>();
    if (!key) return [];
    const add = (value: string, index: number) => {
      const known = found.get(valueKey(value));
      if (!known) found.set(valueKey(value), { value: value.trim(), columns: [index] });
      else if (!known.columns.includes(index)) known.columns.push(index);
    };
    const words = wholeWords(key);
    table.columns.forEach((column, index) => {
      for (const value of column.values ?? []) {
        const each = valueKey(value);
        if (each !== key && each.includes(key) && words.test(each)) add(value, index);
      }
    });
    scan(table, [answer]);
    for (const [index, cells] of scans.get(table)?.get(answer.trim())?.holding ?? []) {
      const type = table.columns[index]?.type;
      if (type === "string" || type === "boolean") for (const cell of cells) add(cell, index);
    }
    return [...found.values()];
  };

  return { scan, find, holders };
}

/** The items whose key is in the question. */
function namedIn<T>(items: readonly T[], keyOf: (item: T) => string, question: string): T[] {
  return items.filter((item) => {
    const key = keyOf(item);
    return key !== "" && question.includes(key);
  });
}

/** Items whose key is in the question first, then the rest in their order; at most `most`, and
 *  whether some were left out. */
function preferred<T>(items: readonly T[], keyOf: (item: T) => string, question: string, most: number): { kept: T[]; cut: boolean } {
  if (items.length <= most) return { kept: [...items], cut: false };
  const named = namedIn(items, keyOf, question);
  const rest = items.filter((item) => !named.includes(item));
  return { kept: [...named, ...rest].slice(0, most), cut: true };
}

/** Choices for a note: the closest first, then the others, each with those the question names
 *  first; as many as fit. */
function choicesOf(closest: readonly string[], others: readonly string[], question: string): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  let characters = 0;
  const ordered = (items: readonly string[]) => [...namedIn(items, valueKey, question), ...items];
  for (const choice of [...ordered(closest), ...ordered(others)]) {
    const key = valueKey(choice);
    if (seen.has(key)) continue;
    const text = shown(choice);
    if (out.length >= MAX_CHOICES || characters + text.length > CHOICE_CHARACTERS) break;
    seen.add(key);
    out.push(text);
    characters += text.length + 2;
  }
  return out;
}

/** The index of the column a text names by its name only: no letter, no place. */
function columnNamed(table: FormTable, text: string): number | undefined {
  const key = valueKey(text.replace(/^[*_`]+|[*_`]+$/g, ""));
  const index = table.header.findIndex((name) => valueKey(name) === key);
  return index === -1 ? undefined : index;
}

/** The index of the column an answer names: by its name, letter or place, or the start of a name cut
 *  with "…" (resolveColumn); or by the number the form put before its name, when the name is that
 *  column's. An answer that lists several choices names none. */
function columnOf(table: FormTable, answer: string): number | undefined {
  const at = (text: string): number | undefined => {
    try {
      const column = resolveColumn(table.header, text);
      return column.datePart ? undefined : column.index;
    } catch {
      return undefined;
    }
  };
  for (const text of variants(answer)) {
    const whole = at(text);
    if (whole !== undefined) return whole;
    if (text.includes(";")) continue;
    const numbered = /^(\d+)[.)]?\s+(.+)$/.exec(text);
    if (numbered && at(numbered[2]!) === Number(numbered[1]) - 1) return Number(numbered[1]) - 1;
  }
  return undefined;
}

/** The values of an answer that lists several: "Europe; Q1", "Europe, Q1", "[Europe, Q1]". A comma
 *  with no space after it, as in "1,250", splits nothing. */
function partsOf(answer: string): string[] {
  const text = answer.trim().replace(/^\[(.*)\]$/, "$1");
  const parts = text
    .split(/\s*;\s*|,\s+/)
    .map((part) => part.trim().replace(/^(["'“])(.*)(["'”])$/, "$2").trim())
    .filter(Boolean);
  return parts.length > 1 ? parts : [];
}

/** The texts the check may look for to read a filter answer: the answer and its parts, as written and
 *  without its edges, and the runs of its parts; a pair's value; each also without a sentence's end or
 *  its edges. */
const lookupsOf = (answers: readonly string[]): string[] =>
  answers.flatMap((answer) => {
    const bare = edgeless(answer.trim());
    return [answer, ...partsOf(answer), bare, ...partsOf(bare), ...runsOf(answer)].flatMap((text) => {
      const pair = PAIR.exec(text);
      return [...variants(text), ...(pair ? variants(pair[3]!) : [])];
    });
  });

/** A filter: the rows whose cell in the column is the value. */
type Filter = { column: number; value: string };

/** How far a filter answer is read: as written (a value, or a list of values), also without the
 *  separators at its ends, or also by its parts. */
type Reach = "written" | "edges" | "parts";
const REACHES: readonly Reach[] = ["written", "edges", "parts"];

/** What the answers pick, once checked. */
type Picks = {
  operation: string;
  table?: FormTable;
  column?: number;
  filters: Filter[];
  /** The columns to group by: the one picked, then each given several filter values. */
  groups: number[];
};

/** The columns a table can be grouped by: those whose values are all listed. */
const groupColumns = (table: FormTable): number[] =>
  table.columns.flatMap((column, index) => (column.values && column.values.length > 0 ? [index] : []));

/** The columns a form lists of `indexes`: all but number columns. A number column is still taken
 *  when an answer names it; listed, its amounts would read as choices to group or filter by. */
const listedOf = (table: FormTable, indexes: readonly number[]): number[] =>
  indexes.filter((index) => table.columns[index]?.type !== "number" && table.columns[index]?.type !== "empty");

/** The columns whose values a form lists, to filter by. */
const valueColumns = (table: FormTable): number[] => listedOf(table, groupColumns(table));

/** The columns of the given types. */
const columnsOfType = (table: FormTable, types: readonly string[]): number[] =>
  table.columns.flatMap((column, index) => (types.includes(column.type) ? [index] : []));

/** The form's line of columns: "1 order_id; 2 region; …". */
function columnList(table: FormTable, indexes: readonly number[], question: string, most: number): string {
  const { kept, cut } = preferred(indexes, (index) => valueKey(table.header[index] ?? ""), question, most);
  const items = kept.map((index) => `${index + 1} ${shown(table.header[index] ?? "")}`);
  return [...items, ...(cut ? ["…"] : [])].join("; ");
}

/** The form's list of a column's values: "Europe; North America; …". */
function valueList(table: FormTable, index: number, question: string, most: number): string {
  const values = table.columns[index]?.values ?? [];
  const { kept, cut } = preferred(values, valueKey, question, most);
  return [...kept.map(shown), ...(cut ? ["…"] : [])].join("; ");
}

/** The last row of a table, read on its own: a pipe table's from its line, a CSV's from the file's
 *  last line. */
function lastRowOf(table: FormTable): string[] | undefined {
  const { document } = table;
  const lines = splitLines(document.text);
  const pieces = new Set(document.meta.lineSplits ?? []);
  let at = table.lastLine !== undefined ? table.lastLine - 1 : lines.length - 1;
  if (table.lastLine === undefined) {
    while (at >= 0 && !lines[at]!.trim()) at--;
    while (at > 0 && pieces.has(at + 1)) at--;
  }
  if (at < 0 || at >= lines.length) return undefined;
  let text = lines[at]!;
  for (let next = at + 1; next < lines.length && pieces.has(next + 1); next++) text += lines[next]!;
  if (table.lastLine !== undefined) return pipeCells(text.trim());
  const csv = document.meta.csvProfile;
  return csv ? [...csvRecords([text], csv.separator)][0]?.cells : undefined;
}

/** A row's first filled cell, when it is a total word: the cell's column and text. */
function totalLabel(cells: readonly string[]): { column: number; label: string } | undefined {
  const column = cells.findIndex((cell) => cell.trim() !== "");
  if (column === -1) return undefined;
  const label = cells[column]!.trim();
  return TOTAL_WORD.test(valueKey(label.replace(/^[*_\s]+|[*_:\s]+$/g, ""))) ? { column, label } : undefined;
}

/**
 * The closing total row of a table: its last row, whose first filled cell is a total word ("Total",
 * "סה"כ") and in which a number is the sum of its column in the rows above. aggregate_table counts it
 * as a row, so a call leaves it out. The rows are read only when the last one starts with a total word.
 */
function totalRowOf(table: FormTable): { column: number; label: string } | undefined {
  const last = lastRowOf(table);
  if (!last || !totalLabel(last)) return undefined;
  const sums = new Map<number, { sum: number; count: number }>();
  let previous: string[] | undefined;
  let rows = 0;
  for (const cells of rowsOf(table)) {
    if (previous) {
      previous.forEach((cell, index) => {
        const number = parseNumber(cell);
        if (number === undefined) return;
        const total = sums.get(index) ?? { sum: 0, count: 0 };
        sums.set(index, { sum: total.sum + number, count: total.count + 1 });
      });
    }
    previous = cells;
    rows++;
  }
  const total = previous ? totalLabel(previous) : undefined;
  if (!previous || !total || rows < 3) return undefined;
  for (const [index, { sum, count }] of sums) {
    const value = parseNumber(previous[index] ?? "");
    if (index !== total.column && count >= 2 && value !== undefined && Math.abs(value - sum) <= Math.max(0.005, Math.abs(sum) * 1e-9)) {
      return total;
    }
  }
  return undefined;
}

/** A table skill's form and its check, for the question's tables. */
export type TableForm = {
  /** The form at the first size that `fits`, or undefined when none does. */
  form: Form | undefined;
  /** Checks a reply's answers; `unread`: its other "label: answer" lines. */
  check(answers: FormAnswers, ask?: number, unread?: readonly string[]): FormCheck<Picks>;
  call(picks: Picks): ToolCall | undefined;
  /** The answers as a record's picks: a field's line, or the lines of the list field. */
  picks(answers: FormAnswers): Record<string, string | string[]>;
};

/**
 * The form of a table skill for `tables`, at the first size `fits` takes: the lists are cut, the
 * values named in the question kept first, until it fits. With several tables a "table" field comes
 * first, and the columns and values are listed by table.
 */
export function tableForm(skill: Skill, tables: readonly FormTable[], questionText: string, fits: (form: Form) => boolean): TableForm {
  const { roles, fields: askFields } = rolesOf(skill);
  const several = tables.length > 1;
  const question = valueKey(questionText);
  const operations = [...roles.operation.choices.filter((choice) => choice !== "none"), "none"];
  const finder = valueFinder();
  // A line of a column's name, as "region: Europe", is a filter: the names are the filters' other labels.
  const columnNames = [...new Set(tables.flatMap((table) => table.header.map(flat)).filter(Boolean))];

  const fields: FormField[] = [
    ...(several ? [{ name: TABLE_FIELD }] : []),
    ...askFields.map((field): FormField =>
      "source" in field && field.source === "table-values"
        ? { name: field.name, lines: FILTER_LINES, otherLabels: columnNames }
        : { name: field.name },
    ),
  ];
  const noFit = `If no choice fits the question, write ${roles.operation.name}: none.`;

  const build = (columnsMost: number, valuesMost: number): Form => {
    const only = tables[0]!;
    const intro = several
      ? "Fill in this form for the question below, about one of these tables. Pick each answer from its list, or write none."
      : `Fill in this form for the question below, about the table in ${only.label}. Pick each answer from its list, or write none.`;
    const lines = [roles.groups ? `${intro} ${roles.groups} gives one result for each value of its column.` : intro, ""];
    if (several) lines.push(`${TABLE_FIELD}: ${tables.map((table, at) => `${at + 1} ${table.label}`).join("; ")}; none`);
    for (const field of askFields) {
      if ("choices" in field) {
        lines.push(`${field.name}: ${operations.join("; ")}`);
        continue;
      }
      if (field.source === "table-columns") {
        if (!several) {
          lines.push(`${field.name}: ${[columnList(only, only.header.map((_, index) => index), question, columnsMost), "none"].join("; ")}`);
        } else {
          lines.push(`${field.name}: a column of that table, or none`);
          tables.forEach((table, at) => lines.push(`  table ${at + 1}: ${columnList(table, table.header.map((_, index) => index), question, columnsMost)}`));
        }
      } else if (field.source === "table-values") {
        const listed = tables.flatMap((table, at) =>
          valuesMost <= 0
            ? []
            : valueColumns(table).map((index) => {
                const where = several ? `table ${at + 1}, ${shown(table.header[index] ?? "")}` : shown(table.header[index] ?? "");
                return `  ${where}: ${valueList(table, index, question, valuesMost)}`;
              }),
        );
        lines.push(
          listed.length > 0
            ? `${field.name}: up to ${FILTER_LINES} lines, each one value from these lists, or none`
            : `${field.name}: up to ${FILTER_LINES} lines, each one value from the table, or none`,
          ...listed,
        );
      } else {
        const groupable = tables.map((table) => listedOf(table, groupColumns(table)));
        if (!groupable.some((indexes) => indexes.length > 0)) {
          lines.push(`${field.name}: none`);
        } else if (!several) {
          lines.push(`${field.name}: ${[columnList(only, groupable[0]!, question, columnsMost), "none"].join("; ")}`);
        } else {
          lines.push(`${field.name}: a column of that table, or none`);
          tables.forEach((table, at) => {
            if (groupable[at]!.length > 0) lines.push(`  table ${at + 1}: ${columnList(table, groupable[at]!, question, columnsMost)}`);
          });
        }
      }
    }
    return { body: lines.join("\n"), fields, noFit };
  };

  let form: Form | undefined;
  for (const [columnsMost, valuesMost] of CUTS) {
    const candidate = build(columnsMost, valuesMost);
    if (fits(candidate)) {
      form = candidate;
      break;
    }
  }

  /** The table an answer names: its number, its label, or its file's name when that file has one table. */
  const tableNamed = (answer: string): FormTable | undefined => {
    for (const text of variants(answer)) {
      const numbered = /^(\d+)[.)]?(?:\s+(.+))?$/.exec(text);
      if (numbered) {
        const table = tables[Number(numbered[1]) - 1];
        if (table && (!numbered[2] || valueKey(numbered[2]) === valueKey(table.label))) return table;
      }
      const key = valueKey(numbered?.[2] ?? text);
      const byLabel = tables.find((table) => valueKey(table.label) === key);
      if (byLabel) return byLabel;
      const byFile = tables.filter((table) => valueKey(table.document.meta.name) === key);
      if (byFile.length === 1) return byFile[0];
    }
    return undefined;
  };

  /** Whether a none word is a value the question asks about: "N/A" in "How many have the status N/A?". */
  const namedNone = (answer: string): boolean => {
    const key = noneKey(answer);
    return /\p{L}/u.test(key) && wholeWords(key).test(question);
  };

  // The answers of the form's own lines, by field; the lines of a column's values are the filters'.
  // askForm leaves out a line a reply copies from the form, so it is no answer. A copy with separators
  // at its ends ("group: 1 Item; none :") is that copy, and no answer either: without them, its parts
  // would be a pick. A copy that askForm did not take for one (written with "="), refused as written,
  // is not read by its parts. As in askForm, a line of one word, a colon and one word ("channel:
  // Direct") may be an answer.
  const copies = new Map<string, Set<string>>();
  for (const line of form?.body.split("\n") ?? []) {
    const text = line.trim();
    const colon = text.indexOf(":");
    if (colon <= 0 || (/^\S+$/.test(text.slice(0, colon).trim()) && /^\S+$/.test(text.slice(colon + 1).trim()))) continue;
    const own = fields.find((field) => valueKey(field.name) === valueKey(text.slice(0, colon)));
    const name = own?.name ?? roles.values;
    if (!name) continue;
    let keys = copies.get(name);
    if (!keys) copies.set(name, (keys = new Set()));
    keys.add(valueKey(edgeless(own ? text.slice(colon + 1) : text)));
  }
  /** Whether an answer of a field is one of the form's lines for it, the separators at its ends aside:
   *  "edged" when it has some, "written" when it has none. */
  const copied = (field: string | undefined, answer: string | undefined): "edged" | "written" | undefined => {
    if (field === undefined || answer === undefined || !copies.get(field)?.has(valueKey(edgeless(answer)))) return undefined;
    return edgeless(answer.trim()) === answer.trim() ? "written" : "edged";
  };

  const first = (answers: FormAnswers, name: string | undefined): string | undefined =>
    name === undefined ? undefined : answers[name]?.[0]?.trim();

  /** Every column of a table, by index. */
  const everyColumn = (table: FormTable): number[] => table.header.map((_, index) => index);

  /** A filter answer of one value, or "column = value": the column and the value, or a miss. With
   *  `written`, the answer is read only as the check read it before an answer's edges were left out. */
  const resolveOne = (table: FormTable, answer: string, field: string, written = false): { picked: Filter[] } | { miss: FormMiss; found: boolean } => {
    const forms = written ? writtenVariants : variants;
    const named = (index: number) => shown(table.header[index] ?? "");
    const pair = PAIR.exec(answer);
    const pairColumn = pair ? columnNamed(table, pair[1]!) : undefined;
    if (pair && pairColumn !== undefined) {
      if (!EQUALS.has(pair[2]!)) {
        return { miss: { field, value: answer, reason: "is not one value: a filter keeps the rows that have one value" }, found: true };
      }
      let close: string[] = [];
      for (const text of forms(pair[3]!)) {
        const found = finder.find(table, text, [pairColumn]);
        const value = found.exact.get(pairColumn);
        if (value !== undefined) return { picked: [{ column: pairColumn, value }] };
        if (close.length === 0) close = found.close;
      }
      const choices = choicesOf(close, table.columns[pairColumn]?.values ?? [], question);
      return { miss: { field, value: answer, reason: `is not a value of ${named(pairColumn)}`, ...(choices.length > 0 ? { choices } : {}) }, found: false };
    }
    let close: string[] = [];
    const all = everyColumn(table);
    for (const text of forms(answer)) {
      const found = finder.find(table, text, all);
      if (found.exact.size === 1) {
        const [column, value] = [...found.exact][0]!;
        return { picked: [{ column, value }] };
      }
      if (found.exact.size > 1) {
        const columns = [...found.exact.keys()];
        return {
          miss: {
            field,
            value: answer,
            reason: `is in ${columns.length} columns: ${columns.map(named).join(" and ")}`,
            choices: [...found.exact].map(([index, value]) => `${named(index)} = ${shown(value)}`),
          },
          found: true,
        };
      }
      if (close.length === 0) close = found.close;
    }
    const listed = valueColumns(table).flatMap((index) => table.columns[index]?.values ?? []);
    const choices = choicesOf(close, listed, question);
    return { miss: { field, value: answer, reason: `is not a value in ${table.label}`, ...(choices.length > 0 ? { choices } : {}) }, found: false };
  };

  /** The values of a list (partsOf), each read by resolveOne: their filters, or the first part's miss;
   *  undefined for an answer that is no list. */
  const resolveList = (table: FormTable, parts: readonly string[], field: string, written = false): { picked: Filter[] } | { miss: FormMiss } | undefined => {
    if (parts.length === 0) return undefined;
    const picked: Filter[] = [];
    for (const part of parts) {
      const one = resolveOne(table, part, field, written);
      if ("miss" in one) return { miss: one.miss };
      picked.push(...one.picked);
    }
    return { picked };
  };

  /** A value written on another field's line, as a filter: exactly one of the values the form lists, of
   *  one column only, that the question names. A number names nothing. */
  const namedValue = (table: FormTable, text: string): Filter | undefined => {
    const key = valueKey(text);
    if (!roles.values || !key || parseNumber(text) !== undefined || !question.includes(key)) return undefined;
    const listed = valueColumns(table).flatMap((index) => {
      const value = table.columns[index]?.values?.find((each) => valueKey(each) === key);
      return value === undefined ? [] : [{ column: index, value }];
    });
    if (listed.length !== 1) return undefined;
    const exact = finder.find(table, text, everyColumn(table)).exact;
    return exact.size === 1 && exact.has(listed[0]!.column) ? listed[0] : undefined;
  };

  /** The runs of the answers of other lines that may be values the form lists (namedValue): what the
   *  check's read of the rows looks for, for them. */
  const lineLookups = (table: FormTable, answers: ReadonlyArray<string | undefined>): string[] => {
    const listed = new Set(valueColumns(table).flatMap((index) => (table.columns[index]?.values ?? []).map(valueKey)));
    return answers.flatMap((answer) => (answer ? runsOf(answer).filter((text) => listed.has(valueKey(text))) : []));
  };

  /**
   * An answer that is no choice as written, read by what its parts name, the longest run of them first,
   * so that a choice or a value with a separator in it ("Amount - USD", "Pro - Annual") is read whole:
   * a none word is left out, `kindOf` reads a run as a choice of the field, and `valueOf` as a value
   * (namedValue). The one choice they name, if any, and the values. undefined when two runs name
   * different choices, a part names nothing, the answer has no part, or a none word is one the
   * question asks about as a value. Without `valueOf` (the table not known yet), a part that names no
   * choice is kept in `others`.
   */
  const readParts = <T>(
    answer: string,
    kindOf: (text: string) => T | undefined,
    valueOf?: (text: string) => Filter | undefined,
  ): { choice?: T; values: Filter[]; others: string[] } | undefined => {
    const { texts, run } = piecesOf(answer);
    if (texts.length === 0) return undefined;
    let choice: T | undefined;
    const values: Filter[] = [];
    const others: string[] = [];
    for (let at = 0; at < texts.length; ) {
      let next = at;
      for (let last = texts.length - 1; last >= at && next === at; last--) {
        const text = run(at, last);
        if (last === at && isNone(text)) {
          if (namedNone(text)) return undefined;
          next = last + 1;
          continue;
        }
        const own = kindOf(text);
        const value = own === undefined ? valueOf?.(text) : undefined;
        if (own !== undefined) {
          if (choice !== undefined && own !== choice) return undefined;
          choice = own;
          next = last + 1;
        } else if (value) {
          values.push(value);
          next = last + 1;
        } else if (last === at) {
          if (valueOf) return undefined;
          others.push(text);
          next = last + 1;
        }
      }
      at = next;
    }
    return { ...(choice !== undefined ? { choice } : {}), values, others };
  };

  /** The value of a column on another field's line, for readParts: none when the skill has no filters. */
  const lineValue = (table: FormTable) => (text: string) => namedValue(table, text);

  /**
   * The one value that holds a text as whole words, for a text that is no value as written and has 3
   * characters or more: when exactly one value holds it, in one column, and the question names that
   * value. Also the values that hold it, for a note.
   */
  const heldBy = (table: FormTable, text: string): { value?: Filter; holders: string[] } => {
    const key = valueKey(text);
    if ([...key].length < 3 || finder.find(table, text, everyColumn(table)).exact.size > 0) return { holders: [] };
    const found = finder.holders(table, text);
    const only = found.length === 1 && found[0]!.columns.length === 1 ? found[0]! : undefined;
    if (only && question.includes(valueKey(only.value))) return { value: { column: only.columns[0]!, value: only.value }, holders: [only.value] };
    return { holders: found.map((each) => each.value) };
  };

  /** The value of a column that a text is: as written, or the one value that holds it. */
  const valueIn = (table: FormTable, text: string, column: number): string | undefined => {
    for (const variant of variants(text)) {
      const value = finder.find(table, variant, [column]).exact.get(column);
      if (value !== undefined) return value;
    }
    const held = heldBy(table, text).value;
    return held?.column === column ? held.value : undefined;
  };

  /**
   * A filter answer that is no value as written, read by its parts, the longest run of them first, so
   * that a value or a column with a separator in it ("9:15", "Pro - Annual") is read whole: a none word
   * is left out; a run that is a value as written is that value, unless it is a number; a column
   * followed by a value of that column is that filter ("4: UMBRELLA INC"), unless the column is named by
   * its place and the value is a number ("9: 15" may be the time 9:15); a part that is no value is
   * the one value that holds it as whole words (heldBy), and a longer run that values hold is not split.
   * A column with no value of it after it, a number, a value in two columns, a run that several values
   * hold or a part that names nothing: the answer names nothing here, and the values that hold the run
   * are given for a note.
   */
  const filterParts = (table: FormTable, answer: string, field: string): { picked: Filter[] } | { holders: string[] } => {
    const { texts, run } = piecesOf(answer);
    if (texts.length === 0) return { holders: [] };
    const picked: Filter[] = [];
    for (let at = 0; at < texts.length; ) {
      let next = at;
      for (let last = texts.length - 1; last >= at && next === at; last--) {
        const text = run(at, last);
        const one = last === at;
        if (one && isNone(text)) {
          if (namedNone(text)) return { holders: [] };
          next = last + 1;
          continue;
        }
        if (!one && parseNumber(text) === undefined) {
          const whole = resolveOne(table, text, field);
          if ("picked" in whole) {
            picked.push(...whole.picked);
            next = last + 1;
            continue;
          }
          if (whole.found) return { holders: [] };
        }
        const column = columnOf(table, text);
        if (column !== undefined) {
          // A column's place and a number of that column after it may be one time or ratio ("9:15",
          // "3:1"): no pair.
          const place = parseNumber(text) !== undefined;
          for (let end = texts.length - 1; end > last && next === at; end--) {
            const value = valueIn(table, run(last + 1, end), column);
            if (value === undefined || (place && parseNumber(value) !== undefined)) continue;
            picked.push({ column, value });
            next = end + 1;
          }
          if (next === at) return { holders: [] };
          continue;
        }
        if (one && parseNumber(text) === undefined) {
          const whole = resolveOne(table, text, field);
          if ("picked" in whole) {
            picked.push(...whole.picked);
            next = last + 1;
            continue;
          }
          if (whole.found) return { holders: [] };
        }
        const held = heldBy(table, text);
        if (held.value) {
          picked.push(held.value);
          next = last + 1;
        } else if (one || held.holders.length > 0) return { holders: held.holders };
      }
      at = next;
    }
    return { picked };
  };

  /** Whether an answer names only columns, and none words, by its runs, the longest first: "3", "4
   *  product; none", "Amount - USD". */
  const onlyColumns = (table: FormTable, answer: string): boolean => {
    const { texts, run } = piecesOf(answer);
    let columns = 0;
    for (let at = 0; at < texts.length; ) {
      let next = at;
      for (let last = texts.length - 1; last >= at && next === at; last--) {
        const text = run(at, last);
        if (last === at && isNone(text)) next = last + 1;
        else if (columnOf(table, text) !== undefined) {
          columns++;
          next = last + 1;
        }
      }
      if (next === at) return false;
      at = next;
    }
    return columns > 0;
  };

  /**
   * A filter answer: as today, one value or a list of values (with `reach` "written", only so). Then,
   * for an answer refused so: a line of the form's values copied with separators at its ends is no
   * answer, as the copy itself is, and one copied as written stays refused; the answer without the
   * separators at its ends, as a value or a list of values (with `reach` "edges", only so); and the
   * answer read by its parts (filterParts). A refused answer is refused with today's reason; one that
   * names only a column is a column, not a value, and the values that hold a part come first among the
   * choices.
   */
  const resolveFilter = (table: FormTable, answer: string, field: string, reach: Reach = "parts"): { picked: Filter[] } | { miss: FormMiss } => {
    const whole = resolveOne(table, answer, field, true);
    if (!("miss" in whole) || whole.found) return whole;
    let refused = whole.miss;
    const listed = resolveList(table, partsOf(answer), field, true);
    if (listed && "picked" in listed) return listed;
    if (listed) refused = listed.miss;
    if (reach === "written") return { miss: refused };
    const copy = copied(roles.values, answer);
    if (copy === "edged") return { picked: [] };
    if (copy) return { miss: refused };
    const bare = edgeless(answer.trim());
    if (bare && bare !== answer.trim()) {
      const one = resolveOne(table, bare, field);
      if (!("miss" in one)) return one;
      if (one.found) return { miss: { ...one.miss, value: answer } };
      if (!listed) refused = { ...one.miss, value: answer };
      const list = resolveList(table, partsOf(bare), field);
      if (list && "picked" in list) return list;
    }
    if (reach === "edges") return { miss: refused };
    const read = filterParts(table, answer, field);
    if ("picked" in read) return read;
    const column = onlyColumns(table, answer) && refused.reason === `is not a value in ${table.label}`;
    const choices = read.holders.length > 1 ? choicesOf(read.holders, refused.choices ?? [], question) : refused.choices;
    return {
      miss: {
        ...refused,
        ...(column ? { reason: "is a column, not a value" } : {}),
        ...(choices && choices.length > 0 ? { choices } : {}),
      },
    };
  };

  const check = (answers: FormAnswers, _ask = 1, unread: readonly string[] = []): FormCheck<Picks> => {
    const misses: FormMiss[] = [];
    const miss = (field: string, value: string | undefined, reason: string, choices: string[] = []) =>
      misses.push({ field, value: value ?? "", reason, ...(choices.length > 0 ? { choices } : {}) });
    // The misses in the form's order of fields.
    const missed = (): { misses: FormMiss[] } => {
      const at = (miss: FormMiss) => fields.findIndex((field) => field.name === miss.field);
      return { misses: [...misses].sort((a, b) => at(a) - at(b)) };
    };

    // The operation: one of the list's words. "none" asks for nothing, whatever the other answers.
    const operationAnswer = first(answers, roles.operation.name);
    const operationWord = (text: string): string | undefined => operations.find((word) => valueKey(word) === valueKey(text));
    let operation = operationAnswer === undefined ? undefined : variants(operationAnswer).map(operationWord).find((word) => word !== undefined);
    if (operation === "none") return { picks: { operation: "none", filters: [], groups: [] } };
    if (operationAnswer === undefined || operationAnswer === "") miss(roles.operation.name, "", "no answer", operations);
    /**
     * An operation that is no word as written, read by its parts: the word among them, and, once the
     * table is known, the values among them, which join the filters. The form's line copied is no
     * answer, or refused as written. Without the table, only the misses that need no value are known.
     */
    const operationParts = (table: FormTable | undefined): Filter[] => {
      if (operation !== undefined || !operationAnswer) return [];
      const copy = copied(roles.operation.name, operationAnswer);
      if (copy) {
        if (copy === "edged") miss(roles.operation.name, "", "no answer", operations);
        else miss(roles.operation.name, operationAnswer, "is not a choice", operations);
        return [];
      }
      const read = readParts(operationAnswer, operationWord, table ? lineValue(table) : undefined);
      if (!read) miss(roles.operation.name, operationAnswer, "is not a choice", operations);
      else if (read.choice !== undefined) operation = read.choice;
      else if (table || read.others.length === 0) miss(roles.operation.name, "", "no answer", operations);
      else miss(roles.operation.name, operationAnswer, "is not a choice", operations);
      return read?.values ?? [];
    };

    const columnAnswer = first(answers, roles.column);
    // The filter answers: a none word is none, unless the question asks about it as a value ("N/A").
    const filterAnswers = (roles.values ? answers[roles.values] ?? [] : [])
      .map((answer) => answer.trim())
      .filter((answer) => answer && (!isNone(answer) || namedNone(answer)));
    if (roles.values && filterAnswers.length > FILTER_LINES) {
      miss(roles.values, filterAnswers.slice(FILTER_LINES).join("; "), `is more than the ${FILTER_LINES} filters a reply may have`);
    }
    const kept = filterAnswers.slice(0, FILTER_LINES);
    const groupAnswer = first(answers, roles.groups);

    // The table: the one there is, the one the answer names, or the only one where the column and
    // the filter values are: read as written first, then without their edges, then by their parts.
    let table: FormTable | undefined = several ? undefined : tables[0];
    if (several) {
      const tableAnswer = first(answers, TABLE_FIELD);
      if (!isNone(tableAnswer)) {
        table = tableNamed(tableAnswer!);
        if (!table) miss(TABLE_FIELD, tableAnswer, "is not a table on the form", tables.map((each) => each.label));
      } else {
        const fits = (each: FormTable, reach: Reach) => {
          if (!isNone(columnAnswer) && !variants(columnAnswer!).some((text) => columnNamed(each, text) !== undefined)) return false;
          finder.scan(each, lookupsOf(kept));
          return kept.every((answer) => !("miss" in resolveFilter(each, answer, roles.values!, reach)) || (isNone(answer) && namedNone(answer)));
        };
        let fitting: FormTable[] = [];
        for (const reach of REACHES) {
          fitting = tables.filter((each) => fits(each, reach));
          if (fitting.length > 0) break;
        }
        if (fitting.length === 1 && (!isNone(columnAnswer) || kept.length > 0)) table = fitting[0];
        else miss(TABLE_FIELD, "", "no answer", tables.map((each) => each.label));
      }
    }
    if (!table) {
      operationParts(undefined);
      return missed();
    }
    const at = table;
    const named = (index: number) => shown(at.header[index] ?? "");

    // One read of the rows for what the check may look for: the filter answers, the lines of other
    // labels, and the values on the lines of the operation, the column and the group.
    const unreadAnswers = unread.map((line) => /^[^:=]*[:=]+\s*(.*)$/.exec(line)?.[1]?.trim() ?? "").filter(Boolean);
    finder.scan(at, [...lookupsOf(kept), ...unreadAnswers.flatMap(variants), ...lineLookups(at, [operationAnswer, columnAnswer, groupAnswer])]);

    // Values written on the lines of the operation, the column and the group, which join the filters.
    const lineValues: Filter[] = operationParts(at);
    // Sum and average need a number column; min and max a number or a date column.
    const types = operation === "min" || operation === "max" ? ["number", "date"] : operation !== undefined && operation in METRICS ? ["number"] : undefined;
    const kind = types && types.length > 1 ? "a number or date column" : "a number column";

    // A reply that left out the filters or the group, and has a line of another label whose answer
    // is a column or a text value of the table, may have written them so: asked again, not read as none.
    const all = at.header.map((_, index) => index);
    const meant = unreadAnswers.some(
      (answer) =>
        parseNumber(answer) === undefined &&
        (columnNamed(at, answer) !== undefined || variants(answer).some((text) => finder.find(at, text, all).exact.size > 0)),
    );
    if (meant) {
      if (roles.values && answers[roles.values] === undefined) miss(roles.values, "", "no answer");
      if (roles.groups && answers[roles.groups] === undefined) miss(roles.groups, "", "no answer");
    }

    // The column: by name, letter or place; of the type the operation needs.
    let column: number | undefined;
    if (roles.column) {
      const fitting = types ? columnsOfType(at, types).map(named) : [];
      if (isNone(columnAnswer)) {
        if (types) {
          if (columnAnswer === undefined || columnAnswer === "") miss(roles.column, "", "no answer", fitting);
          else miss(roles.column, columnAnswer, `is not a choice for ${operation}, which needs ${kind}`, fitting);
        }
      } else {
        column = columnOf(at, columnAnswer!);
        const answerKey = valueKey(columnAnswer!);
        const close = at.header.filter((name) => {
          const key = valueKey(name);
          return key.includes(answerKey) || (key.length >= 3 && answerKey.includes(key));
        });
        const copy = column === undefined ? copied(roles.column, columnAnswer) : undefined;
        if (copy === "edged") {
          // The form's line, copied: no answer.
          if (types) miss(roles.column, "", "no answer", fitting);
        } else if (column === undefined) {
          // No column as written: the one its parts name, and the values among them. The form's
          // line, copied, is refused as written.
          const read = copy ? undefined : readParts(columnAnswer!, (part) => columnOf(at, part), lineValue(at));
          if (!read) {
            miss(roles.column, columnAnswer, "is not a column", choicesOf(close, types ? fitting : at.header, question));
          } else {
            column = read.choice;
            lineValues.push(...read.values);
            if (column === undefined && types) miss(roles.column, "", "no answer", fitting);
          }
        }
        if (column !== undefined && types && !types.includes(at.columns[column]?.type ?? "")) {
          miss(roles.column, columnAnswer, `is not ${kind}`, choicesOf(close.filter((name) => fitting.includes(shown(name))), fitting, question));
          column = undefined;
        }
      }
    } else if (types) {
      throw new Error(`The skill "${skill.name}" asks for ${operation} with no column field.`);
    }

    // The filters: each a value of exactly one column, by the lists and the rows; a list of values
    // when the whole answer is none. Several values of one column with a full value list group by it.
    const filters: Filter[] = [];
    const spread: number[] = [];
    const join = (pick: Filter, answer: string) => {
      const same = filters.find((filter) => filter.column === pick.column);
      if (!same) filters.push(pick);
      else if (valueKey(same.value) === valueKey(pick.value) || spread.includes(pick.column)) return;
      else if (groupColumns(at).includes(pick.column)) spread.push(pick.column);
      else miss(roles.values!, answer, `is a second value of ${named(pick.column)}: a filter keeps one value of a column`);
    };
    for (const answer of kept) {
      const resolved = resolveFilter(at, answer, roles.values!);
      if ("miss" in resolved) {
        if (!(isNone(answer) && namedNone(answer))) misses.push(resolved.miss);
        continue;
      }
      for (const pick of resolved.picked) join(pick, answer);
    }

    // The group: a column whose values are all listed.
    const groups: number[] = [];
    if (roles.groups && !isNone(groupAnswer)) {
      const groupable = groupColumns(at);
      const offered = [...listedOf(at, groupable), ...groupable.filter((index) => !listedOf(at, groupable).includes(index))].map(named);
      let group = columnOf(at, groupAnswer!);
      let refused = false;
      const copy = group === undefined ? copied(roles.groups, groupAnswer) : undefined;
      if (group === undefined && copy !== "edged") {
        // No column as written: the one its parts name, and the values among them. The form's line,
        // copied, is no answer, or refused as written.
        const read = copy ? undefined : readParts(groupAnswer!, (part) => columnOf(at, part), lineValue(at));
        if (!read) refused = true;
        else {
          group = read.choice;
          lineValues.push(...read.values);
        }
      }
      if (refused) miss(roles.groups, groupAnswer, "is not a column", choicesOf([], offered, question));
      else if (group !== undefined && !groupable.includes(group)) miss(roles.groups, groupAnswer, "has too many values to group by", choicesOf([], offered, question));
      else if (group !== undefined) groups.push(group);
    }
    // The values on the other lines join the filters after the filter lines' own.
    for (const pick of lineValues) join(pick, pick.value);
    for (const index of spread) if (!groups.includes(index)) groups.push(index);

    if (misses.length > 0) return missed();
    return {
      picks: {
        operation: operation!,
        table: at,
        ...(column !== undefined ? { column } : {}),
        filters: filters.filter((filter) => !spread.includes(filter.column)),
        groups,
      },
    };
  };

  const totals = new Map<FormTable, { column: number; label: string } | undefined>();
  const call = (picks: Picks): ToolCall | undefined => {
    const { table } = picks;
    if (picks.operation === "none" || !table) return undefined;
    // A column by its name, or by its place when another column has the same name.
    const ref = (index: number): string => {
      const name = table.header[index] ?? "";
      const same = table.header.filter((other) => valueKey(other) === valueKey(name)).length;
      return same === 1 ? name : String(index + 1);
    };
    const metric = picks.operation === "count" ? "count" : `${METRICS[picks.operation]}:${ref(picks.column!)}`;
    const filters: Array<{ column: string; op: string; value?: string }> = picks.filters.map((filter) => ({
      column: ref(filter.column),
      op: "=",
      value: filter.value,
    }));
    const filtered = (index: number) => picks.filters.some((filter) => filter.column === index);
    // A count of a column counts its rows that have a value in it.
    if (picks.operation === "count" && picks.column !== undefined && !filtered(picks.column)) {
      filters.push({ column: ref(picks.column), op: "not_empty" });
    }
    // A closing total row would count its rows twice.
    if (!totals.has(table)) totals.set(table, totalRowOf(table));
    const total = totals.get(table);
    if (total && !filtered(total.column)) filters.push({ column: ref(total.column), op: "!=", value: total.label });
    return {
      id: "skill_1",
      name: "aggregate_table",
      args: {
        document_id: table.document.meta.id,
        ...(table.named ? { table: String(table.table) } : {}),
        metrics: [metric],
        ...(filters.length > 0 ? { filters } : {}),
        ...(picks.groups.length > 0 ? { group_by: picks.groups.map(ref) } : {}),
      },
    };
  };

  const picks = (answers: FormAnswers): Record<string, string | string[]> =>
    Object.fromEntries(
      fields.flatMap((field) => {
        const lines = answers[field.name];
        if (!lines) return [];
        return [[field.name, (field.lines ?? 1) > 1 ? [...lines] : lines[0] ?? ""]];
      }),
    );

  return { form, check, call, picks };
}
