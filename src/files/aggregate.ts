import { DocumentTextError } from "./errors.js";
import { composed, foldCase, sliceWhole, splitLines } from "../core/text-utils.js";
import type { StoredDocument } from "./types.js";

export const MAX_AGGREGATE_GROUPS = 10_000;
export const MAX_SHOWN_GROUPS = 200;
export const MAX_DISTINCT_VALUES = 1_000_000;
const CITED_LINES = 3;
const MAX_COLUMNS = 1_024;
const MAX_RECORD_LINES = 1_000;
const MAX_VALUE = 500;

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

export type DatePart = "year" | "month" | "day";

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
};

export function parseNumber(raw: string): number | undefined {
  let text = raw.trim();
  if (!text || text.length > 64) return undefined;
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
  if (/[\s']/.test(text)) {
    if (!/^\d{1,3}(?:[\s']\d{3})+(?:[.,]\d+)?$/.test(text)) return undefined;
    text = text.replace(/[\s']/g, "");
  }
  if (/^\d{1,3}(?:,\d{3})+(?:\.\d+)?$/.test(text)) text = text.replace(/,/g, "");
  else if (/^\d{1,3}(?:\.\d{3})+,\d+$/.test(text)) text = text.replace(/\./g, "").replace(",", ".");
  else if (/^\d+,\d+$/.test(text)) text = text.replace(",", ".");
  if (!/^(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?$/i.test(text)) return undefined;
  const value = Number(text);
  return Number.isFinite(value) ? (negative ? -value : value) : undefined;
}

const valueKey = (value: string) =>
  sliceWhole(foldCase(composed(value.replace(/\s+/g, " ").trim())), MAX_VALUE);

const ISO_DATE = /^(\d{4})-(\d{2})-(\d{2})/;
const SEPARATOR_ROW = /^\|(?:\s*:?-{3,}:?\s*\|)+\s*$/;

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

function splitCsvLine(
  line: string,
  separator: string,
  carry?: { fields: string[]; field: string },
): { fields: string[]; open: boolean; field: string } {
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

type ColumnRef = { index: number; name: string; datePart?: DatePart; byLetter?: boolean };

function letterNumber(name: string): number | undefined {
  if (!/^[A-Z]{1,3}$/i.test(name)) return undefined;
  let number = 0;
  for (const letter of name.toUpperCase()) number = number * 26 + letter.charCodeAt(0) - 64;
  return number;
}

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

function columnOf(header: string[], given: string): ColumnRef {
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
  if (index === -1) {
    const listed = header
      .slice(0, 40)
      .map((column) => JSON.stringify(column))
      .join(", ");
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
type GroupState = {
  key: Record<string, string>;
  count: number;
  sums: number[];
  numbers: number[];
  minimums: Array<number | string | undefined>;
  maximums: Array<number | string | undefined>;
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
  const wantedTable = request.table;
  const metricsGiven = request.metrics && request.metrics.length > 0 ? request.metrics : ["count"];
  const limit = Math.min(MAX_SHOWN_GROUPS, Math.max(1, Math.trunc(request.limit ?? 50)));
  const givenHeaderRows =
    request.headerRows === undefined
      ? undefined
      : Math.min(5, Math.max(0, Math.trunc(request.headerRows) || 0));
  if ((request.groupBy?.length ?? 0) > 3) throw new Error("group_by takes at most 3 columns.");

  const allLines = splitLines(document.text);

  let tableNumber = 0;
  let chosen = false;
  let inPipeTable = false;
  let header: string[] | undefined;
  let headerLine = 0;
  let letters = false;
  let filters: Filter[] = [];
  let groupColumns: ColumnRef[] = [];
  let metrics: Metric[] = [];
  const groups = new Map<string, GroupState>();
  let rowsRead = 0;
  let rowsMatched = 0;
  let otherRows = 0;
  const pending: Array<{ row: string[]; line: number }> = [];
  let headerCount = 0;
  let repeatedHeaders = 0;
  let irregularRows = 0;
  let distinctValues = 0;
  let distinctCapped = false;
  let notNumbers: number[] = [];
  let lastHeaderKey: string | undefined;

  const isWanted = (num: number): boolean => {
    if (wantedTable === undefined || wantedTable === "") return num === 1;
    const given = String(wantedTable).trim();
    if (/^\d+$/.test(given)) return Number(given) === num;
    return num === 1;
  };

  const resolve = (row: string[]) => {
    header = row.map((cell, index) => cell || (letters ? columnLetter(index + 1) : `Column ${index + 1}`));
    const columns = header;
    filters = (request.filters ?? []).map((filter) => {
      if (!FILTER_OPS.includes(filter.op)) {
        throw new Error(`A filter's op must be one of ${FILTER_OPS.map((op) => `"${op}"`).join(", ")}.`);
      }
      const value = filter.value === undefined || filter.value === null ? "" : String(filter.value);
      if (value === "" && filter.op !== "empty" && filter.op !== "not_empty" && filter.op !== "=" && filter.op !== "!=") {
        throw new Error(`The filter on ${JSON.stringify(filter.column)} needs a value.`);
      }
      const resolved: Filter = {
        column: columnOf(columns, String(filter.column ?? "")),
        op: filter.op,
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
    groupColumns = (request.groupBy ?? []).map((col) => columnOf(columns, String(col)));
    metrics = metricsGiven.map((rawMetric) => {
      const m = String(rawMetric).trim();
      if (m.toLowerCase() === "count") return { name: "count", op: "count" };
      const colon = m.indexOf(":");
      if (colon === -1) {
        throw new Error(`Metric ${JSON.stringify(m)} must be "count" or "<op>:<column>".`);
      }
      const op = m.slice(0, colon).trim().toLowerCase() as AggregateOp;
      const colName = m.slice(colon + 1).trim();
      if (!AGGREGATE_OPS.includes(op) || op === "count") {
        throw new Error(`Metric op ${JSON.stringify(op)} must be one of sum, avg, min, max, count_distinct.`);
      }
      const col = columnOf(columns, colName);
      return { name: `${op}:${col.name}`, op, column: col };
    });
    notNumbers = metrics.map(() => 0);
  };

  const addRow = (row: string[], line: number) => {
    if (!header) return;
    if (row.length !== header.length) irregularRows++;
    const key = row.map((c) => valueKey(c)).join("\0");
    if (lastHeaderKey && key === lastHeaderKey) {
      repeatedHeaders++;
      return;
    }
    rowsRead++;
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
        const cmpVal: number | string | undefined = num ?? (cell.trim() || undefined);
        if (cmpVal === undefined) continue;
        const curMin = state.minimums[i];
        const curMax = state.maximums[i];
        if (metric.op === "min") {
          if (
            curMin === undefined ||
            (typeof cmpVal === "number" && typeof curMin === "number"
              ? cmpVal < curMin
              : String(cmpVal) < String(curMin))
          ) {
            state.minimums[i] = cmpVal;
          }
        } else {
          if (
            curMax === undefined ||
            (typeof cmpVal === "number" && typeof curMax === "number"
              ? cmpVal > curMax
              : String(cmpVal) > String(curMax))
          ) {
            state.maximums[i] = cmpVal;
          }
        }
      }
    }
  };

  if (kind === "csv") {
    tableNumber = 1;
    chosen = isWanted(1);
    if (!chosen) {
      throw new Error(`No table ${String(wantedTable)} in ${document.meta.name} (this CSV has 1 table).`);
    }
    const separator = csvSeparator(allLines.slice(0, 15).filter((l) => l.trim().length > 0));
    let open: { fields: string[]; field: string; line: number; lines: number } | undefined;
    for (let i = 0; i < allLines.length; i++) {
      const lineNum = i + 1;
      const text = allLines[i]!;
      if (!open && !text.trim()) continue;
      const parsed = splitCsvLine(text, separator, open);
      if (parsed.open) {
        if (!open) open = { fields: parsed.fields, field: parsed.field, line: lineNum, lines: 1 };
        else if (open.lines < MAX_RECORD_LINES) {
          open.fields = parsed.fields;
          open.field = parsed.field;
          open.lines++;
        } else {
          open = undefined;
        }
        continue;
      }
      const startLine = open ? open.line : lineNum;
      open = undefined;
      if (!header) {
        if (givenHeaderRows === 0) {
          letters = true;
          headerLine = startLine;
          headerCount = 0;
          resolve(parsed.fields.map((_, idx) => columnLetter(idx + 1)));
          addRow(parsed.fields, startLine);
        } else {
          headerLine = startLine;
          headerCount = 1;
          lastHeaderKey = parsed.fields.map((c) => valueKey(c)).join("\0");
          resolve(parsed.fields);
        }
      } else {
        addRow(parsed.fields, startLine);
      }
    }
  } else {
    // Markdown / pipe tables
    for (let i = 0; i < allLines.length; i++) {
      const lineNum = i + 1;
      const trimmed = allLines[i]!.trim();
      const isPipe = trimmed.length > 1 && trimmed.startsWith("|") && trimmed.endsWith("|");
      if (!isPipe) {
        if (inPipeTable && chosen) break;
        inPipeTable = false;
        continue;
      }
      if (!inPipeTable) {
        inPipeTable = true;
        tableNumber++;
        chosen = isWanted(tableNumber);
      }
      if (!chosen) continue;
      if (SEPARATOR_ROW.test(trimmed)) continue;
      const cells = pipeCells(trimmed);
      if (!header) {
        pending.push({ row: cells, line: lineNum });
        if (givenHeaderRows === 0) {
          headerLine = lineNum;
          headerCount = 0;
          resolve(cells.map((_, idx) => `Column ${idx + 1}`));
          for (const item of pending) addRow(item.row, item.line);
          pending.length = 0;
        } else {
          headerLine = pending[0]!.line;
          headerCount = 1;
          lastHeaderKey = pending[0]!.row.map((c) => valueKey(c)).join("\0");
          resolve(pending[0]!.row);
          pending.length = 0;
        }
      } else {
        addRow(cells, lineNum);
      }
    }
  }

  if (!header) {
    throw new Error(`No table found in ${document.meta.name}.`);
  }

  const outGroups: AggregateGroup[] = [...groups.values()].map((st) => {
    const values: Record<string, number | string | null> = {};
    for (let i = 0; i < metrics.length; i++) {
      const m = metrics[i]!;
      if (m.op === "count") values[m.name] = st.count;
      else if (m.op === "sum") values[m.name] = st.numbers[i]! > 0 ? tidy(st.sums[i]!) : null;
      else if (m.op === "avg") values[m.name] = st.numbers[i]! > 0 ? tidy(st.sums[i]! / st.numbers[i]!) : null;
      else if (m.op === "min") values[m.name] = st.minimums[i] ?? null;
      else if (m.op === "max") values[m.name] = st.maximums[i] ?? null;
      else if (m.op === "count_distinct") values[m.name] = st.distinct[i]?.size ?? 0;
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

  return {
    table: kind === "csv" ? `CSV (${document.meta.name})` : `Table ${tableNumber}`,
    tables: tableNumber,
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
  };
}
