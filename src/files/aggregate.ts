import { DocumentTextError } from "./errors.js";
import { plural, sliceWhole, splitLines } from "../core/text-utils.js";
import {
  csvRecords,
  csvSeparatorOf,
  headerNames,
  letterNumber,
  listedName,
  parseNumber,
  pipeRows,
  repeatsHeader,
  resolveColumn,
  valueKey,
  type ColumnRef,
  type DatePart,
  type TableRecord,
} from "./tables.js";
import type { StoredDocument } from "./types.js";

export { csvSeparator, parseNumber, pipeCells } from "./tables.js";
export type { DatePart } from "./tables.js";

export const MAX_AGGREGATE_GROUPS = 10_000;
export const MAX_SHOWN_GROUPS = 200;
export const MAX_DISTINCT_VALUES = 1_000_000;
const CITED_LINES = 3;
/** The values a result with no rows lists for an "=" filter: those that contain the value asked for. */
const MAX_CONTAINING = 10;
/** How many of them are counted. */
const MAX_CONTAINING_COUNTED = 1_000;
const LISTED_TABLES = 10;
const LISTED_COLUMNS = 8;

export type AggregateOp = "count" | "sum" | "avg" | "min" | "max" | "count_distinct";
export const AGGREGATE_OPS: readonly AggregateOp[] = ["count", "sum", "avg", "min", "max", "count_distinct"];

export type FilterOp =
  | "="
  | "!="
  | ">"
  | ">="
  | "<"
  | "<="
  | "contains"
  | "not_contains"
  | "starts_with"
  | "empty"
  | "not_empty";
export const FILTER_OPS: readonly FilterOp[] = [
  "=",
  "!=",
  ">",
  ">=",
  "<",
  "<=",
  "contains",
  "not_contains",
  "starts_with",
  "empty",
  "not_empty",
];

export type AggregateRequest = {
  table?: string | number;
  filters?: Array<{ column: string; op: FilterOp; value?: string | number }>;
  groupBy?: string[];
  metrics?: string[];
  orderBy?: "metric" | "key";
  headerRows?: number;
  limit?: number;
};

export type AggregateGroup = {
  key: Record<string, string>;
  count: number;
  values: Record<string, number | string | null>;
  lines: number[];
};

export type AggregateResult = {
  table: string;
  tables: number;
  columns: string[];
  headerLine: number;
  rowsRead: number;
  rowsMatched: number;
  groups: AggregateGroup[];
  totalGroups: number;
  otherRows: number;
  headerRows: number;
  title?: string;
  repeatedHeaders: number;
  irregularRows: number;
  distinctCapped: boolean;
  notNumbers: Record<string, number>;
  compared?: Array<{ column: string; op: FilterOp; with: string }>;
  /** When no row matched: each "=" filter whose value no row has, with the column's first 10 values
   *  that contain it, and how many such values there are (counted up to 1,000). */
  unmatched?: Array<{ column: string; value: string; containing: string[]; count: number }>;
};

/** A filter op as a model may write it: "==" is "=". */
export function filterOpOf(op: string): FilterOp | undefined {
  const text = op.trim().toLowerCase();
  const named = text === "==" || text === "===" ? "=" : text === "!==" ? "!=" : text;
  return (FILTER_OPS as readonly string[]).includes(named) ? (named as FilterOp) : undefined;
}

const quotedOps = () => FILTER_OPS.map((op) => `"${op}"`).join(", ");

const ISO_DATE = /^(\d{4})-(\d{2})-(\d{2})/;

function columnLetter(index: number): string {
  let n = index;
  let out = "";
  while (n > 0) {
    n--;
    out = String.fromCharCode(65 + (n % 26)) + out;
    n = Math.floor(n / 26);
  }
  return out;
}

const ORDER_OPS: ReadonlySet<FilterOp> = new Set(["<", "<=", ">", ">="]);

function columnsNamedBy(
  header: string[],
  filter: { op: FilterOp; value: string; number: number | undefined },
  column: ColumnRef,
): number[] {
  if (!ORDER_OPS.has(filter.op) || filter.number !== undefined) return [];
  const wanted = valueKey(filter.value);
  if (!wanted) return [];
  const full = header.flatMap((name, at) => (valueKey(name) === wanted ? [at] : []));
  if (full.length) return full;
  const number = column.byLetter ? letterNumber(filter.value.trim()) : undefined;
  return number !== undefined && number <= header.length ? [number - 1] : [];
}

function compareCells(left: string, right: string, op: FilterOp): boolean {
  const leftKey = valueKey(left);
  const rightKey = valueKey(right);
  const leftNumber = parseNumber(left);
  const rightNumber = parseNumber(right);
  if (!leftKey || !rightKey || (leftNumber === undefined) !== (rightNumber === undefined)) return false;
  const order =
    leftNumber !== undefined && rightNumber !== undefined
      ? Math.sign(leftNumber - rightNumber)
      : leftKey === rightKey
        ? 0
        : leftKey < rightKey
          ? -1
          : 1;
  return op === ">" ? order > 0 : op === ">=" ? order >= 0 : op === "<" ? order < 0 : order <= 0;
}

type Metric = { name: string; op: AggregateOp; column?: ColumnRef };
type Filter = {
  column: ColumnRef;
  op: FilterOp;
  value: string;
  number: number | undefined;
  key: string;
  against?: ColumnRef;
};
/** An "=" filter watched until a row matches: whether its value is in the column, and the values that
 *  contain it (the first 10 listed, up to 1,000 counted). */
type Probe = { filter: Filter; hits: number; containing: Map<string, string>; counted: Set<string> };
type GroupState = {
  key: Record<string, string>;
  count: number;
  sums: number[];
  numbers: number[];
  minimums: Array<number | string | undefined>;
  maximums: Array<number | string | undefined>;
  /** Per min or max metric: its cells that are not numbers. */
  texts: number[];
  distinct: Array<Set<string> | undefined>;
  lines: number[];
};

function compare(cell: string, filter: Filter): boolean {
  const key = valueKey(cell);
  switch (filter.op) {
    case "empty":
      return key === "";
    case "not_empty":
      return key !== "";
    case "contains":
      return key.includes(filter.key);
    case "not_contains":
      return !key.includes(filter.key);
    case "starts_with":
      return key.startsWith(filter.key);
  }
  const number = parseNumber(cell);
  if (filter.number !== undefined && number === undefined && filter.op !== "=" && filter.op !== "!=") {
    return false;
  }
  const order =
    number !== undefined && filter.number !== undefined
      ? Math.sign(number - filter.number)
      : key === filter.key
        ? 0
        : key < filter.key
          ? -1
          : 1;
  switch (filter.op) {
    case "=":
      return order === 0;
    case "!=":
      return order !== 0;
    case ">":
      return order > 0;
    case ">=":
      return order >= 0;
    case "<":
      return order < 0;
    case "<=":
      return order <= 0;
  }
  return false;
}

const tidy = (value: number) => Number(value.toPrecision(15));

function dateValue(cell: string, part: DatePart): string {
  const m = ISO_DATE.exec(cell.trim());
  if (!m) return cell.trim() || "(empty)";
  if (part === "year") return m[1]!;
  if (part === "month") return `${m[1]}-${m[2]}`;
  return `${m[1]}-${m[2]}-${m[3]}`;
}

const METRIC_OPS = "sum, avg, min, max and count_distinct";

/** Column names for an error: the first few, quoted. */
function columnsListed(header: readonly string[], most = LISTED_COLUMNS): string {
  const listed = header.slice(0, most).map(listedName).join(", ");
  return header.length > most ? `${listed}, …` : listed;
}

/** A metric of a request against the table's header. A wrong one says what to write instead. */
function metricOf(
  given: string,
  header: readonly string[],
  columnOf: (name: string) => ColumnRef = (name) => resolveColumn(header, name),
): Metric {
  const metric = given.trim();
  if (metric.toLowerCase() === "count") return { name: "count", op: "count" };
  const colon = metric.indexOf(":");
  if (colon === -1) {
    const op = metric.toLowerCase();
    if ((AGGREGATE_OPS as readonly string[]).includes(op)) {
      throw new DocumentTextError(
        `Metric ${JSON.stringify(metric)} needs a column after a colon: "${op}:" and one of the columns ${columnsListed(header)}.`,
        `Metric ${JSON.stringify(metric)} has no column.`,
      );
    }
    const named = header.find((column) => valueKey(column) === valueKey(metric));
    if (named !== undefined) {
      throw new DocumentTextError(
        `Metric ${JSON.stringify(metric)} is a column with no op. Write the op, a colon and the column, as in "sum:${named}"; the ops are ${METRIC_OPS}. "count" alone counts rows.`,
        "A metric names a column with no op.",
      );
    }
    throw new DocumentTextError(
      `Metric ${JSON.stringify(metric)} is not "count" and has no colon. A metric is "count", or an op, a colon and a column; the ops are ${METRIC_OPS}.`,
      "A metric has no op.",
    );
  }
  const op = metric.slice(0, colon).trim().toLowerCase();
  const columnName = metric.slice(colon + 1).trim();
  if (op === "count") {
    throw new DocumentTextError(
      `Metric ${JSON.stringify(metric)}: "count" takes no column. Write "count" to count rows, or "count_distinct:${columnName}" to count the column's different values.`,
      "A count metric has a column.",
    );
  }
  if (!(AGGREGATE_OPS as readonly string[]).includes(op)) {
    // "revenue:sum" is the op and the column the other way round.
    const after = columnName.toLowerCase();
    const example = (AGGREGATE_OPS as readonly string[]).includes(after)
      ? after === "count" ? "count" : `${after}:${metric.slice(0, colon).trim()}`
      : `sum:${columnName}`;
    throw new DocumentTextError(
      `Metric ${JSON.stringify(metric)} has the op ${JSON.stringify(op)}. The ops are ${METRIC_OPS}, as in ${JSON.stringify(example)}.`,
      `Metric op ${JSON.stringify(op)} is not known.`,
    );
  }
  const column = columnOf(columnName);
  return { name: `${op}:${column.name}`, op: op as AggregateOp, column };
}

/** The table number a request asks for: 2, "2", "Table 2" or "#2". Not given: table 1. Any other
 *  text: undefined. */
function tableNumberOf(table: string | number | undefined): number | undefined {
  if (table === undefined || table === "") return 1;
  const number = /^(?:table|t)?\s*#?\s*(\d+)$/i.exec(String(table).trim());
  return number ? Number(number[1]) : undefined;
}

/** The header row of each pipe table of a text. */
function* tableHeaders(lines: readonly string[], continued?: readonly number[]): Generator<TableRecord> {
  let last = 0;
  for (const record of pipeRows(lines, continued)) {
    if (record.table === last) continue;
    last = record.table;
    yield record;
  }
}

/** The error for a table the text does not have (`given` as the request wrote it): it lists the tables there are. */
function noTable(name: string, lines: readonly string[], given: string, continued?: readonly number[]): Error {
  const listed: string[] = [];
  let count = 0;
  for (const record of tableHeaders(lines, continued)) {
    count++;
    if (listed.length < LISTED_TABLES) {
      listed.push(`table ${record.table} (header on line ${record.line}: ${columnsListed(headerNames(record.cells))})`);
    }
  }
  if (count === 0) {
    return new Error(
      `No table found in ${name}. aggregate_table reads CSV files and pipe tables, whose lines start and end with "|".`,
    );
  }
  const more = count > listed.length ? `; and ${count - listed.length} more` : "";
  return new DocumentTextError(
    `No table ${given} in ${name}. It has ${count} ${plural(count, "table")}: ${listed.join("; ")}${more}. Pass one of their numbers as "table".`,
    `No table ${given} in this file (${count} ${plural(count, "table")}).`,
  );
}

/** The number of a text's only pipe table, for a request that names a table by text. */
function onlyTable(name: string, lines: readonly string[], given: string, continued?: readonly number[]): number {
  let count = 0;
  for (const _header of tableHeaders(lines, continued)) if (++count > 1) break;
  if (count !== 1) throw noTable(name, lines, JSON.stringify(sliceWhole(given.trim(), 60)), continued);
  return 1;
}

/** A column error, with the other tables whose header has that column, by name. */
function withOtherTables(error: unknown, given: string, lines: readonly string[], wanted: number, continued?: readonly number[]): unknown {
  if (!(error instanceof DocumentTextError) || !error.message.startsWith("No column ")) return error;
  const name = valueKey(given.replace(/:(?:year|month|day)$/i, ""));
  const tables: number[] = [];
  for (const record of tableHeaders(lines, continued)) {
    if (record.table !== wanted && record.cells.some((cell) => valueKey(cell) === name)) tables.push(record.table);
    if (tables.length === 3) break;
  }
  if (tables.length === 0) return error;
  const which =
    tables.length === 1
      ? `Table ${tables[0]} has it: pass its number as "table".`
      : `Tables ${tables.join(", ")} have it: pass one of their numbers as "table".`;
  return new DocumentTextError(`${error.message} ${which}`, error.eventMessage);
}

/**
 * Exact aggregation engine over CSV/TSV files and Markdown `| cell |` tables.
 * Computes `count`, `sum:col`, `avg:col`, `min:col`, `max:col`, `count_distinct:col`
 * with exact filters, up to 3 `group_by` columns (with `:year`/`:month`/`:day`), and `order_by`.
 */
export async function aggregateTable(
  document: StoredDocument,
  request: AggregateRequest,
  signal?: AbortSignal,
): Promise<AggregateResult> {
  signal?.throwIfAborted();
  const format = document.meta.format;
  const kind: "csv" | "pipes" = format === "csv" ? "csv" : "pipes";
  const metricsGiven = request.metrics && request.metrics.length > 0 ? request.metrics : ["count"];
  const limit = Math.min(MAX_SHOWN_GROUPS, Math.max(1, Math.trunc(request.limit ?? 50)));
  const givenHeaderRows =
    request.headerRows === undefined
      ? undefined
      : Math.min(5, Math.max(0, Math.trunc(request.headerRows) || 0));
  if ((request.groupBy?.length ?? 0) > 3) throw new Error("group_by takes at most 3 columns.");

  const allLines = splitLines(document.text);
  const splits = document.meta.lineSplits;
  // A table named by text, not by its number: a CSV's one table, or a file's only pipe table.
  const wanted =
    tableNumberOf(request.table) ?? (kind === "csv" ? 1 : onlyTable(document.meta.name, allLines, String(request.table), splits));
  if (kind === "csv" && wanted !== 1) {
    throw new Error(
      `No table ${String(request.table)} in ${document.meta.name}: a CSV file is 1 table. Leave out "table", or pass 1.`,
    );
  }

  let header: string[] | undefined;
  let headerKeys: string[] | undefined;
  let headerLine = 0;
  let filters: Filter[] = [];
  let probes: Probe[] = [];
  let groupColumns: ColumnRef[] = [];
  let metrics: Metric[] = [];
  const groups = new Map<string, GroupState>();
  let rowsRead = 0;
  let rowsMatched = 0;
  let otherRows = 0;
  let headerCount = 0;
  let repeatedHeaders = 0;
  let irregularRows = 0;
  let distinctValues = 0;
  let distinctCapped = false;
  let notNumbers: number[] = [];

  const resolve = (row: string[]) => {
    header = headerNames(row);
    const columns = header;
    // A column this table lacks may be in another table of the file: the error names it.
    const columnOf = (given: string): ColumnRef => {
      try {
        return resolveColumn(columns, given);
      } catch (error) {
        throw kind === "pipes" ? withOtherTables(error, given, allLines, wanted, splits) : error;
      }
    };
    filters = (request.filters ?? []).map((filter) => {
      const op = typeof filter.op === "string" ? filterOpOf(filter.op) : undefined;
      if (!op) {
        throw new Error(`Filter op ${JSON.stringify(filter.op ?? null)} is not one of ${quotedOps()}.`);
      }
      const value = filter.value === undefined || filter.value === null ? "" : String(filter.value);
      if (value === "" && op !== "empty" && op !== "not_empty" && op !== "=" && op !== "!=") {
        throw new Error(
          `The filter on ${JSON.stringify(filter.column)} with op "${op}" needs a value. The ops that take none are "empty" and "not_empty".`,
        );
      }
      const resolved: Filter = {
        column: columnOf(String(filter.column ?? "")),
        op,
        value,
        number: parseNumber(value),
        key: valueKey(value),
      };
      const named = columnsNamedBy(columns, resolved, resolved.column);
      if (named.length === 1 && named[0] !== resolved.column.index) {
        resolved.against = { index: named[0]!, name: columns[named[0]!]! };
      }
      return resolved;
    });
    probes = filters
      .filter((filter) => filter.op === "=" && !filter.against && filter.key !== "")
      .map((filter) => ({ filter, hits: 0, containing: new Map<string, string>(), counted: new Set<string>() }));
    groupColumns = (request.groupBy ?? []).map((col) => columnOf(String(col)));
    metrics = metricsGiven.map((metric) => metricOf(String(metric), columns, columnOf));
    notNumbers = metrics.map(() => 0);
  };

  const addRow = (row: string[], line: number) => {
    if (!header) return;
    if (row.length !== header.length) irregularRows++;
    if (headerKeys && repeatsHeader(row, headerKeys)) {
      repeatedHeaders++;
      return;
    }
    rowsRead++;
    // Until a row matches, each "=" filter notes whether its value is in the column at all, and
    // which values contain it.
    if (rowsMatched === 0) {
      for (const probe of probes) {
        const cell = row[probe.filter.column.index] ?? "";
        if (compare(cell, probe.filter)) {
          probe.hits++;
        } else if (probe.hits === 0 && probe.counted.size < MAX_CONTAINING_COUNTED) {
          const key = valueKey(cell);
          if (!key.includes(probe.filter.key) || probe.counted.has(key)) continue;
          probe.counted.add(key);
          if (probe.containing.size < MAX_CONTAINING) probe.containing.set(key, cell.trim());
        }
      }
    }
    for (const filter of filters) {
      const cell = row[filter.column.index] ?? "";
      if (filter.against) {
        const right = row[filter.against.index] ?? "";
        if (!compareCells(cell, right, filter.op)) return;
      } else if (!compare(cell, filter)) {
        return;
      }
    }
    rowsMatched++;

    const groupKeyObj: Record<string, string> = {};
    const groupKeyParts: string[] = [];
    for (const col of groupColumns) {
      const raw = row[col.index] ?? "";
      const val = col.datePart ? dateValue(raw, col.datePart) : raw.trim() || "(empty)";
      const label = col.datePart ? `${col.name}:${col.datePart}` : col.name;
      groupKeyObj[label] = val;
      groupKeyParts.push(valueKey(val));
    }
    const groupMapKey = groupKeyParts.join("\x1f");

    let state = groups.get(groupMapKey);
    if (!state) {
      if (groups.size >= MAX_AGGREGATE_GROUPS) {
        otherRows++;
        return;
      }
      state = {
        key: groupKeyObj,
        count: 0,
        sums: metrics.map(() => 0),
        numbers: metrics.map(() => 0),
        minimums: metrics.map(() => undefined),
        maximums: metrics.map(() => undefined),
        texts: metrics.map(() => 0),
        distinct: metrics.map((m) => (m.op === "count_distinct" ? new Set<string>() : undefined)),
        lines: [],
      };
      groups.set(groupMapKey, state);
    }

    state.count++;
    if (state.lines.length < CITED_LINES) state.lines.push(line);

    for (let i = 0; i < metrics.length; i++) {
      const metric = metrics[i]!;
      if (metric.op === "count" || !metric.column) continue;
      const cell = row[metric.column.index] ?? "";
      if (metric.op === "count_distinct") {
        const vk = valueKey(cell);
        if (vk) {
          const set = state.distinct[i]!;
          if (!set.has(vk)) {
            if (distinctValues < MAX_DISTINCT_VALUES) {
              set.add(vk);
              distinctValues++;
            } else {
              distinctCapped = true;
            }
          }
        }
        continue;
      }
      const num = parseNumber(cell);
      if (metric.op === "sum" || metric.op === "avg") {
        if (num === undefined) {
          if (cell.trim()) notNumbers[i] = (notNumbers[i] ?? 0) + 1;
        } else {
          state.sums[i] = (state.sums[i] ?? 0) + num;
          state.numbers[i] = (state.numbers[i] ?? 0) + 1;
        }
      } else if (metric.op === "min" || metric.op === "max") {
        const value: number | string | undefined = num ?? (cell.trim() || undefined);
        if (value === undefined) continue;
        if (typeof value === "string") state.texts[i] = (state.texts[i] ?? 0) + 1;
        const kept = metric.op === "min" ? state.minimums : state.maximums;
        const current = kept[i];
        // A number wins over text: text is compared only in a group with no numbers.
        const lower = metric.op === "min";
        const better =
          current === undefined ||
          (typeof value === "number"
            ? typeof current !== "number" || (lower ? value < current : value > current)
            : typeof current === "string" && (lower ? value < current : value > current));
        if (better) kept[i] = value;
      }
    }
  };

  const records: Iterable<TableRecord> =
    kind === "csv" ? csvRecords(allLines, csvSeparatorOf(allLines, splits), splits) : pipeRows(allLines, splits);
  for (const record of records) {
    if (record.table < wanted) continue;
    if (record.table > wanted) break;
    if (!header) {
      headerLine = record.line;
      if (givenHeaderRows === 0) {
        headerCount = 0;
        resolve(record.cells.map((_, idx) => (kind === "csv" ? columnLetter(idx + 1) : `Column ${idx + 1}`)));
        addRow(record.cells, record.line);
      } else {
        headerCount = 1;
        headerKeys = record.cells.map(valueKey);
        resolve(record.cells);
      }
    } else {
      addRow(record.cells, record.line);
    }
  }

  if (!header) {
    throw kind === "csv"
      ? new Error(`No table found in ${document.meta.name}.`)
      : noTable(document.meta.name, allLines, String(wanted), splits);
  }

  const outGroups: AggregateGroup[] = [...groups.values()].map((st) => {
    const values: Record<string, number | string | null> = {};
    for (let i = 0; i < metrics.length; i++) {
      const m = metrics[i]!;
      if (m.op === "count") values[m.name] = st.count;
      else if (m.op === "sum") values[m.name] = st.numbers[i]! > 0 ? tidy(st.sums[i]!) : null;
      else if (m.op === "avg") values[m.name] = st.numbers[i]! > 0 ? tidy(st.sums[i]! / st.numbers[i]!) : null;
      else if (m.op === "min" || m.op === "max") {
        const value = (m.op === "min" ? st.minimums[i] : st.maximums[i]) ?? null;
        // Beside numbers, its text cells were skipped, as a sum skips them.
        if (typeof value === "number") notNumbers[i] = (notNumbers[i] ?? 0) + (st.texts[i] ?? 0);
        values[m.name] = value;
      } else if (m.op === "count_distinct") values[m.name] = st.distinct[i]?.size ?? 0;
    }
    return {
      key: st.key,
      count: st.count,
      values,
      lines: st.lines,
    };
  });

  const primaryMetric = metrics[0]!.name;
  if (request.orderBy === "key") {
    outGroups.sort((a, b) => {
      const ka = Object.values(a.key).join("\0");
      const kb = Object.values(b.key).join("\0");
      return ka < kb ? -1 : ka > kb ? 1 : 0;
    });
  } else {
    outGroups.sort((a, b) => {
      const va = a.values[primaryMetric];
      const vb = b.values[primaryMetric];
      if (typeof va === "number" && typeof vb === "number") return vb - va;
      return b.count - a.count;
    });
  }

  const notNumbersMap: Record<string, number> = {};
  for (let i = 0; i < metrics.length; i++) {
    if (notNumbers[i]! > 0) notNumbersMap[metrics[i]!.name] = notNumbers[i]!;
  }

  const compared = filters
    .filter((f) => f.against !== undefined)
    .map((f) => ({ column: f.column.name, op: f.op, with: f.against!.name }));
  const unmatched =
    rowsMatched === 0
      ? probes
          .filter((probe) => probe.hits === 0)
          .map((probe) => ({
            column: probe.filter.column.name,
            value: probe.filter.value,
            containing: [...probe.containing.values()],
            count: probe.counted.size,
          }))
      : [];

  return {
    table: kind === "csv" ? `CSV (${document.meta.name})` : `Table ${wanted}`,
    tables: wanted,
    columns: header,
    headerLine,
    rowsRead,
    rowsMatched,
    groups: outGroups.slice(0, limit),
    totalGroups: outGroups.length,
    otherRows,
    headerRows: headerCount,
    repeatedHeaders,
    irregularRows,
    distinctCapped,
    notNumbers: notNumbersMap,
    ...(compared.length > 0 ? { compared } : {}),
    ...(unmatched.length > 0 ? { unmatched } : {}),
  };
}
