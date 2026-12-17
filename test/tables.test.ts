// The table reader, the table profiles and aggregate_table: they read a file the same way, so a
// profile's columns, rows and values are what aggregate_table finds. Also the card's table lines,
// the tool errors that say what to send, and which files have or are tables.
import { describe, expect, it } from "vitest";
import {
  aggregateTable,
  askWithHarness,
  createDocumentTools,
  DEFAULT_BROWSER_BUDGET,
  hasTable,
  ingestDocument,
  isTable,
  MemoryDocumentStore,
  planDocuments,
  renderCard,
  resolveColumn,
  valueKey,
  withTableProfiles,
  type CsvColumnProfile,
  type ModelAdapter,
  type ModelRequest,
  type StoredDocument,
  type TableProfile,
} from "../src/index.js";
import { wrapLongLines } from "../src/core/text-utils.js";
import { csvRecords, hasPipeRow, parseNumber, pipeRows } from "../src/files/tables.js";

/** 400 orders, with a blank line and a repeated header halfway, then quoted cells: a comma in a
 *  cell, a number with a thousands comma, and a cell over two lines. */
function salesCsv(): string {
  const regions = ["Europe", "Asia", "Americas", "Africa"];
  const products = ["HarnessPro", "Widget", "Gadget"];
  const lines = ["order_id,region,product,units,revenue"];
  for (let i = 1; i <= 400; i++) {
    lines.push(`${1000 + i},${regions[i % 4]},${products[i % 3]},${1 + (i % 9)},${100 + ((i * 37) % 90) * 10}`);
    if (i === 200) lines.push("", "order_id,region,product,units,revenue");
  }
  lines.push('1401,Europe,"Widget, large",2,"1,250"', '1402,Asia,"Gadget', 'mini",3,90');
  return lines.join("\n");
}

const prose = (from: number, count: number) =>
  Array.from({ length: count }, (_, at) => `Paragraph ${from + at}: keep the checklist current and note each change.`);

/** Prose with two pipe tables: case variants in the first, a repeated header and an empty cell in the second. */
const HANDBOOK = [
  "# Operations guide",
  "",
  ...prose(1, 20),
  "",
  "## Teams",
  "| Team | Tickets | Hours |",
  "| --- | ---: | ---: |",
  "| Alpha | 12 | 30 |",
  "| beta | 7 | 18 |",
  "| ALPHA | 3 | 9 |",
  "",
  ...prose(21, 20),
  "",
  "## Services",
  "| Service | Port | Owner |",
  "|:---|:---:|---|",
  "| api | 8000 | core |",
  "| Service | Port | Owner |",
  "| auth | 8001 | core |",
  "| cache | 8002 |  |",
].join("\n");

/** A bank statement laid out from a spreadsheet: a title, a period and a blank line, then the table
 *  with its header on line 4, then a total and a note. */
const STATEMENT = [
  "דף חשבון 98-765-432",
  "תקופה: 01/02/26 - 28/02/26",
  "",
  "| תאריך | תיאור | חובה | זכות | יתרה |",
  "| --- | --- | --- | --- | --- |",
  "| 2026-02-01 | משכורת |  | 9800 | 11200 |",
  "| 2026-02-03 | ארנונה | 640.25 |  | 10559.75 |",
  "| 2026-02-09 | סופר | 312.4 |  | 10247.35 |",
  "",
  'סה"כ · חובה: 952.65 · זכות: 9800',
  "* לא אישור רשמי",
].join("\n");

const column = (columns: readonly CsvColumnProfile[], name: string): CsvColumnProfile => {
  const found = columns.find((c) => c.name === name);
  if (!found) throw new Error(`no column ${name}`);
  return found;
};

const keysOf = (values: readonly string[]) => [...values].map(valueKey).sort();

/** aggregate_table and a profile agree on a table: its header, rows, values, counts and ranges. */
async function expectAgreement(document: StoredDocument, table: number | undefined, profile: {
  line: number;
  rows: number;
  columns: CsvColumnProfile[];
}) {
  const all = await aggregateTable(document, { ...(table ? { table } : {}), metrics: ["count"] });
  expect(all.headerLine).toBe(profile.line);
  expect(all.rowsRead).toBe(profile.rows);
  expect(all.columns).toEqual(profile.columns.map((c) => c.name));
  for (const col of profile.columns) {
    const name = col.name;
    const facts = await aggregateTable(document, {
      ...(table ? { table } : {}),
      metrics: ["count_distinct:" + name, "min:" + name, "max:" + name],
    });
    expect(facts.groups[0]?.values[`count_distinct:${name}`] ?? 0).toBe(col.distinctEstimate);
    if (col.type === "number") {
      expect(facts.groups[0]?.values[`min:${name}`]).toBe(col.min);
      expect(facts.groups[0]?.values[`max:${name}`]).toBe(col.max);
    }
    if (col.values) {
      const groups = await aggregateTable(document, {
        ...(table ? { table } : {}),
        groupBy: [name],
        metrics: ["count"],
        limit: 200,
        filters: [{ column: name, op: "not_empty" }],
      });
      expect(keysOf(groups.groups.map((g) => g.key[name]!))).toEqual(keysOf(col.values));
      // Each value is shown as the first cell that has it, as aggregate_table shows a group.
      expect(groups.groups.map((g) => g.key[name]).sort()).toEqual([...col.values].sort());
    }
  }
}

describe("the table reader, the profiles and aggregate_table agree", () => {
  it("on a sales CSV: every row, a repeated header, quoted cells and a cell over two lines", async () => {
    const text = salesCsv();
    const doc = await ingestDocument({ id: "sales", name: "sales.csv", text });
    const profile = doc.meta.csvProfile!;
    expect(profile.rowCount).toBe(402);
    expect(profile.headerLine).toBe(1);
    expect(profile.columns.map((c) => c.type)).toEqual(["number", "string", "string", "number", "number"]);
    await expectAgreement(doc, undefined, { line: profile.headerLine!, rows: profile.rowCount, columns: profile.columns });

    // The reader: one record per row, the quoted cell over two lines read as one.
    const records = [...csvRecords(text.split("\n"))];
    expect(records).toHaveLength(1 + 402 + 1);
    expect(records.at(-1)).toEqual({ table: 1, line: 405, cells: ["1402", "Asia", "Gadget\nmini", "3", "90"] });

    expect(column(profile.columns, "region").values).toEqual(["Asia", "Americas", "Africa", "Europe"]);
    expect(column(profile.columns, "product").values).toEqual(["Widget", "Gadget", "HarnessPro", "Widget, large", "Gadget\nmini"]);
    expect(column(profile.columns, "revenue")).toMatchObject({ min: 90, max: 1250 });
    // 402 ids: counted exactly, too many to list.
    expect(column(profile.columns, "order_id")).toMatchObject({ distinctEstimate: 402, min: 1001, max: 1402 });
    expect(column(profile.columns, "order_id").values).toBeUndefined();
    expect(column(profile.columns, "order_id").distinctCapped).toBeUndefined();

    const agg = await aggregateTable(doc, { metrics: ["count"] });
    expect(agg.repeatedHeaders).toBe(1);
  });

  it("on a Markdown file with two pipe tables between prose", async () => {
    const doc = await ingestDocument({ id: "guide", name: "guide.md", text: HANDBOOK });
    const tables = doc.meta.tables!;
    expect(tables.map(({ table, line, lastLine, rows }) => ({ table, line, lastLine, rows }))).toEqual([
      { table: 1, line: 25, lastLine: 29, rows: 3 },
      { table: 2, line: 53, lastLine: 58, rows: 3 },
    ]);
    for (const table of tables) await expectAgreement(doc, table.table, table);

    // Case variants are one value, shown as its first cell.
    expect(column(tables[0]!.columns, "Team")).toMatchObject({ type: "string", nonEmpty: 3, distinctEstimate: 2, values: ["Alpha", "beta"] });
    expect(column(tables[0]!.columns, "Tickets")).toMatchObject({ type: "number", min: 3, max: 12, values: ["12", "7", "3"] });
    expect(column(tables[1]!.columns, "Owner")).toMatchObject({ nonEmpty: 2, distinctEstimate: 1, values: ["core"] });
    expect([...pipeRows(HANDBOOK.split("\n"))].map((row) => row.table)).toEqual([1, 1, 1, 1, 2, 2, 2, 2, 2]);
  });

  it("on a laid-out statement whose header is on line 4", async () => {
    const doc = await ingestDocument({ id: "statement", name: "statement.xlsx", text: STATEMENT, format: "markdown" });
    const [table] = doc.meta.tables!;
    expect(table).toMatchObject({ table: 1, line: 4, lastLine: 8, rows: 3 });
    await expectAgreement(doc, 1, table!);
    expect(table!.columns.map((c) => [c.name, c.type])).toEqual([
      ["תאריך", "date"],
      ["תיאור", "string"],
      ["חובה", "number"],
      ["זכות", "number"],
      ["יתרה", "number"],
    ]);
    expect(column(table!.columns, "תיאור").values).toEqual(["משכורת", "ארנונה", "סופר"]);
    expect(column(table!.columns, "חובה")).toMatchObject({ nonEmpty: 2, min: 312.4, max: 640.25 });
    const debits = await aggregateTable(doc, { metrics: ["sum:חובה"] });
    expect(debits.groups[0]?.values["sum:חובה"]).toBe(952.65);
  });
});

describe("a column's type", () => {
  it("is a number for amounts whose empty cells are dashes or n/a, and text when every cell is one", async () => {
    const debits = await ingestDocument({ id: "d", name: "d.csv", text: "item,debit\na,-\nb,25\nc,—\nd,50\ne,n/a\nf,10" });
    expect(column(debits.meta.csvProfile!.columns, "debit")).toMatchObject({ type: "number", nonEmpty: 6, min: 10, max: 50 });
    const dashes = await ingestDocument({ id: "e", name: "e.csv", text: "item,note\na,-\nb,—\nc,-" });
    expect(column(dashes.meta.csvProfile!.columns, "note").type).toBe("string");
  });
});

describe("profile values", () => {
  const csvOf = (values: readonly string[]) => ["value", ...values].join("\n");
  const valuesOf = async (values: readonly string[]) => {
    const doc = await ingestDocument({ id: "v", name: "v.csv", text: csvOf(values) });
    return doc.meta.csvProfile!.columns[0]!;
  };

  it("are listed up to 50 values", async () => {
    const fifty = Array.from({ length: 50 }, (_, at) => `item ${at}`);
    expect((await valuesOf(fifty)).values).toEqual(fifty);
    const many = await valuesOf([...fifty, "item 50"]);
    expect(many.values).toBeUndefined();
    expect(many.distinctEstimate).toBe(51);
  });

  it("are listed up to 2,000 characters", async () => {
    const long = (at: number, length = 80) => `${String(at).padStart(2, "0")}${"x".repeat(length - 2)}`;
    const fits = Array.from({ length: 25 }, (_, at) => long(at));
    expect((await valuesOf(fits)).values).toEqual(fits);
    const over = [...fits.slice(0, 24), long(24, 81)];
    expect((await valuesOf(over)).values).toBeUndefined();
  });

  it("are counted exactly up to 2,000, and say so above it", async () => {
    const column2000 = await valuesOf(Array.from({ length: 2_000 }, (_, at) => `id-${at}`));
    expect(column2000).toMatchObject({ distinctEstimate: 2_000 });
    expect(column2000.distinctCapped).toBeUndefined();
    const column2001 = await valuesOf(Array.from({ length: 2_001 }, (_, at) => `id-${at}`));
    expect(column2001).toMatchObject({ distinctEstimate: 2_000, distinctCapped: true });
  });

  it("merge case and Unicode variants by valueKey, as aggregate_table groups them", async () => {
    expect(valueKey(" North  Europe ")).toBe(valueKey("north europe"));
    expect(valueKey("Café")).toBe(valueKey("CAFÉ"));
    expect(valueKey("ת״א")).toBe(valueKey('ת"א'));
    expect(valueKey("מס׳ 7")).toBe(valueKey("מס' 7"));

    const text = ["branch,amount", "North,1", "north,2", "NORTH,3", '"ת""א",4', "ת״א,5", "Café,6", "CAFÉ,7"].join("\n");
    const doc = await ingestDocument({ id: "b", name: "b.csv", text });
    const branch = doc.meta.csvProfile!.columns[0]!;
    expect(branch).toMatchObject({ distinctEstimate: 3, values: ["North", 'ת"א', "Café"] });
    const groups = await aggregateTable(doc, { groupBy: ["branch"], metrics: ["sum:amount"], orderBy: "key" });
    expect(groups.groups.map((g) => [g.key.branch, g.values["sum:amount"]])).toEqual([
      ["Café", 13],
      ["North", 6],
      ['ת"א', 9],
    ]);
  });

  it("work in Hebrew, in a filter as on the card", async () => {
    const rows = ["תל אביב,120", "חיפה,80", "תל אביב,30", "באר שבע,15"];
    const text = ["סניף,סכום", ...rows, ...rows, ...rows, ...rows].join("\n");
    const doc = await ingestDocument({ id: "h", name: "h.csv", text });
    expect(doc.meta.csvProfile!.columns[0]!.values).toEqual(["תל אביב", "חיפה", "באר שבע"]);
    const sum = await aggregateTable(doc, { filters: [{ column: "סניף", op: "=", value: "תל אביב" }], metrics: ["sum:סכום"] });
    expect(sum.groups[0]?.values["sum:סכום"]).toBe(600);
    expect(renderCard(doc.meta)).toContain('  סניף (string): "תל אביב", "חיפה", "באר שבע"');
  });
});

describe("resolveColumn", () => {
  it("finds a column by name, letter or place, and lists the columns when none matches", () => {
    const header = ["Region", "Amount", "date"];
    expect(resolveColumn(header, " region ")).toEqual({ index: 0, name: "Region" });
    expect(resolveColumn(header, "B")).toEqual({ index: 1, name: "Amount", byLetter: true });
    expect(resolveColumn(header, "3")).toEqual({ index: 2, name: "date" });
    expect(resolveColumn(header, "date:month")).toEqual({ index: 2, name: "date", datePart: "month" });
    expect(() => resolveColumn(header, "total")).toThrow('No column "total" in this table. Its columns are: "Region", "Amount", "date".');
  });

  it("finds a long name by the start that a card or an error lists, with its … or a long start without it", () => {
    const long = "How likely are you to recommend our onboarding program to a friend or a colleague, on a scale from 0 to 10?";
    const header = ["Timestamp", "Team", long];
    expect(resolveColumn(header, `${long.slice(0, 60)}…`)).toEqual({ index: 2, name: long });
    expect(resolveColumn(header, `${long.slice(0, 80)}...`)).toEqual({ index: 2, name: long });
    expect(resolveColumn(header, long.slice(0, 59))).toEqual({ index: 2, name: long });
    // A short start names a column only with its "…", and only the one column it starts.
    expect(() => resolveColumn(header, "How likely")).toThrow('No column "How likely"');
    expect(resolveColumn(header, "How likely…")).toEqual({ index: 2, name: long });
    expect(() => resolveColumn(header, "T…")).toThrow('No column "T…"');
  });
});

describe("the card", () => {
  it("shows a number column's range, a short text column's values, and counts a long one's", async () => {
    const lines = ["order_id,region,customer,revenue,day"];
    for (let i = 1; i <= 300; i++) {
      lines.push(`${i},${["north", "south", "east"][i % 3]},customer ${i % 20},${7800 - i},2026-01-${String(1 + (i % 28)).padStart(2, "0")}`);
    }
    const doc = await ingestDocument({ id: "orders", name: "orders.csv", text: lines.join("\n") });
    const card = renderCard(doc.meta);
    expect(card).toContain("CSV (300 rows, 5 cols, sep=\",\"):\n  order_id (number [1..300])\n");
    expect(card).toContain('  region (string): "south", "east", "north"\n');
    expect(card).toContain('  customer (string, 20 distinct) e.g. "customer 1", "customer 2"\n');
    expect(card).toContain("  revenue (number [7500..7799])\n");
    expect(card).toContain("  day (date [2026-01-01..2026-01-28])\n");
    // No first-row samples for numbers: 7799 is the range's end, not a sample.
    expect(card).not.toContain("e.g. 7799");
    // The preview keeps its 8 lines.
    expect(card.split("\n").filter((line) => /^ {2}\d+\| /.test(line))).toHaveLength(8);
  });

  it("lists whole values that fit, then counts the rest; capped counts get a plus", () => {
    const longValues = Array.from({ length: 12 }, (_, at) => `a rather long value number ${at + 1}`);
    const meta = {
      id: "m",
      name: "m.md",
      mimeType: "text/markdown",
      format: "markdown" as const,
      bytes: 1,
      textBytes: 1,
      jsonBytes: 1,
      characters: 1,
      lines: 1,
      estimatedTokens: 1,
      wrappedLines: 0,
      outline: [],
      tables: [
        {
          table: 2,
          line: 10,
          lastLine: 30,
          rows: 20,
          columns: [
            { name: "note", type: "string", nonEmpty: 20, distinctEstimate: 12, samples: [], values: longValues },
            { name: "id", type: "string", nonEmpty: 20, distinctEstimate: 2_000, distinctCapped: true, samples: ["x1", "x2"] },
          ],
        } satisfies TableProfile,
      ],
      previewLines: [],
      createdAt: "",
    };
    const card = renderCard(meta);
    expect(card).toContain("Table 2 (lines 10-30, 20 rows, 2 cols):\n");
    const note = card.split("\n").find((line) => line.startsWith("  note"))!;
    expect(note).toBe(
      '  note (string): "a rather long value number 1", "a rather long value number 2", "a rather long value number 3", +9 more',
    );
    expect(card).toContain('  id (string, 2,000+ distinct) e.g. "x1", "x2"\n');
  });

  it("gives each pipe table a section with its columns; a small table lists only values that are its rows'", async () => {
    const doc = await ingestDocument({ id: "guide", name: "guide.md", text: HANDBOOK });
    const card = renderCard(doc.meta);
    // "Alpha", "beta" beside the 3 rows would read as the first two rows; "core" is in 2 of 3 rows.
    expect(card).toContain(
      [
        "Table 1 (lines 25-29, 3 rows, 3 cols):",
        "  Team (string, 2 distinct)",
        "  Tickets (number [3..12])",
        "  Hours (number [9..30])",
        "Table 2 (lines 53-58, 3 rows, 3 cols):",
        '  Service (string): "api", "auth", "cache"',
        "  Port (number [8000..8002])",
        "  Owner (string, 1 distinct)",
      ].join("\n"),
    );
  });
});

describe("hasTable and isTable", () => {
  it("decide by content, not format", async () => {
    const csv = await ingestDocument({ id: "c", name: "c.csv", text: "a,b\n1,2" });
    const guide = await ingestDocument({ id: "g", name: "guide.md", text: HANDBOOK });
    const statement = await ingestDocument({ id: "s", name: "s.xlsx", text: STATEMENT, format: "markdown" });
    const plain = await ingestDocument({ id: "p", name: "plain.md", text: "# Notes\n\nNo table here | not one." });
    const textTable = await ingestDocument({ id: "t", name: "t.txt", text: "Totals\n| team | n |\n| --- | --- |\n| a | 1 |" });
    const headerOnly = await ingestDocument({ id: "h", name: "h.md", text: "Intro\n| a lone row |\nOutro" });
    const emptyCsv = await ingestDocument({ id: "e", name: "e.csv", text: "" });

    expect([csv, guide, statement, plain, textTable, headerOnly, emptyCsv].map((d) => hasTable(d.meta))).toEqual([
      true, true, true, false, true, false, false,
    ]);
    // A table: a CSV, or pipe rows on at least half of the non-empty lines (5 of 9 in the statement,
    // 3 of 4 in t.txt, 11 of 54 in the guide).
    expect([csv, guide, statement, plain, textTable, headerOnly, emptyCsv].map((d) => isTable(d))).toEqual([
      true, false, true, false, true, false, false,
    ]);
    // Without its separator row, and with one more line of text, 4 of its 9 lines are pipe rows.
    const noSeparator = await ingestDocument({
      id: "n",
      name: "n.md",
      text: STATEMENT.split("\n").filter((line) => !line.startsWith("| ---")).concat("one more line").join("\n"),
    });
    expect(isTable(noSeparator)).toBe(false);
  });

  it("decide what the files plugin offers and frames", async () => {
    const seen: ModelRequest[] = [];
    const model: ModelAdapter = {
      id: "probe",
      capabilities: { contextTokens: 16_384, supportsTools: true },
      async send(request: ModelRequest) {
        seen.push(request);
        return { text: "Done.", calls: [] };
      },
    };
    const ask = async (doc: StoredDocument) => {
      const store = new MemoryDocumentStore();
      await store.put(doc);
      seen.length = 0;
      await askWithHarness({ store, model, documentIds: [doc.meta.id], messages: [{ role: "user", text: "Totals?" }] });
      // The loop's first request: a table skill's form, which "Done." does not fill in, comes before it.
      const request = seen.find((sent) => sent.purpose !== "form")!;
      return {
        tools: (request.tools ?? []).map((tool) => tool.name),
        framed: JSON.stringify(request.messages).includes(`; document_id ${doc.meta.id};`),
        guide: request.system.includes("aggregate_table"),
      };
    };
    const memo = await ingestDocument({ id: "memo", name: "memo.md", text: "# Memo\n\n| team | n |\n| --- | --- |\n| a | 1 |" });
    expect(await ask(memo)).toEqual({ tools: ["aggregate_table"], framed: true, guide: true });
    const plain = await ingestDocument({ id: "plain", name: "plain.md", text: "# Memo\n\nNo tables." });
    expect(await ask(plain)).toEqual({ tools: [], framed: false, guide: false });
    const textTable = await ingestDocument({ id: "tt", name: "totals.txt", text: "| team | n |\n| --- | --- |\n| a | 1 |" });
    expect(await ask(textTable)).toEqual({ tools: ["aggregate_table"], framed: true, guide: true });

    // A file stored by an older version, without table profiles, is profiled when it is loaded.
    const { tables: _tables, ...oldMeta } = memo.meta;
    expect(await ask({ ...memo, meta: oldMeta })).toEqual({ tools: ["aggregate_table"], framed: true, guide: true });
  });
});

describe("withTableProfiles", () => {
  it("profiles a stored file of an older version again, once", async () => {
    const doc = await ingestDocument({ id: "sales", name: "sales.csv", text: salesCsv() });
    const profile = doc.meta.csvProfile!;
    // An older profile: no header line, no values, and its count from non-empty lines.
    const oldProfile = {
      separator: profile.separator,
      rowCount: 404,
      columnCount: profile.columnCount,
      columns: profile.columns.map(({ values: _values, distinctCapped: _capped, ...rest }) => rest),
    };
    const old: StoredDocument = { ...doc, meta: { ...doc.meta, csvProfile: oldProfile } };
    const upgraded = withTableProfiles(old);
    expect(upgraded.meta.csvProfile).toEqual(profile);
    // Profiled once per stored meta, also when a store hands out a new copy of the document.
    expect(withTableProfiles({ ...old }).meta).toBe(upgraded.meta);
    expect(withTableProfiles(doc)).toBe(doc);

    const guide = await ingestDocument({ id: "g", name: "guide.md", text: HANDBOOK });
    const { tables, ...oldMeta } = guide.meta;
    expect(withTableProfiles({ ...guide, meta: oldMeta }).meta.tables).toEqual(tables);
    const plain = await ingestDocument({ id: "p", name: "p.txt", text: "no pipes at all" });
    expect(withTableProfiles(plain)).toBe(plain);
  });

  it("looks for a line of a pipe table, not any '|': code is no stored table", () => {
    expect(hasPipeRow("const a = b || c;\nconst d = e | f;\n")).toBe(false);
    expect(hasPipeRow("Notes\n  | a | b |  \n")).toBe(true);
    expect(hasPipeRow("| a\nb |")).toBe(false);
  });
});

describe("get_document_overview", () => {
  const overviewOf = async (doc: StoredDocument, maxResultCharacters?: number) => {
    const store = new MemoryDocumentStore();
    await store.put(doc);
    const tools = createDocumentTools({ store, documentIds: [doc.meta.id], budget: DEFAULT_BROWSER_BUDGET, hasTables: true });
    return tools.execute(
      "get_document_overview",
      { document_id: doc.meta.id },
      maxResultCharacters ? { maxResultCharacters } : undefined,
    );
  };

  it("shows a file's tables as the card does: ranges with no samples, short value lists, or samples", async () => {
    const doc = await ingestDocument({ id: "guide", name: "guide.md", text: HANDBOOK });
    const overview = await overviewOf(doc);
    expect(overview.tables).toEqual([
      {
        table: 1,
        line: 25,
        lastLine: 29,
        rows: 3,
        columnCount: 3,
        columns: [
          { name: "Team", type: "string", nonEmpty: 3, distinctEstimate: 2, values: ["Alpha", "beta"] },
          { name: "Tickets", type: "number", nonEmpty: 3, distinctEstimate: 3, min: 3, max: 12 },
          { name: "Hours", type: "number", nonEmpty: 3, distinctEstimate: 3, min: 9, max: 30 },
        ],
      },
      expect.objectContaining({ table: 2, line: 53, rows: 3, columnCount: 3 }),
    ]);
    expect(overview.outline).toBeDefined();
    expect(overview.table_count).toBeUndefined();
  });

  it("drops table columns before the outline when it must be short, and counts tables past 10", async () => {
    const doc = await ingestDocument({ id: "guide", name: "guide.md", text: HANDBOOK.replace(/^## (\w+)$/gm, "## $1\n\n$1 notes.") });
    const short = await overviewOf(doc, 700);
    expect(JSON.stringify(short).length).toBeLessThanOrEqual(700);
    expect(short.outline).toBeDefined();
    expect(short.tables).toEqual([
      { table: 1, line: 27, lastLine: 31, rows: 3, columnCount: 3, columns: [] },
      { table: 2, line: 57, lastLine: 62, rows: 3, columnCount: 3, columns: [] },
    ]);

    const many = Array.from({ length: 12 }, (_, at) => `Part ${at + 1}\n\n| k | v |\n| --- | --- |\n| a | ${at} |\n`).join("\n");
    const overview = await overviewOf(await ingestDocument({ id: "many", name: "many.md", text: many }));
    expect(overview.table_count).toBe(12);
    expect(overview.tables).toHaveLength(10);
  });
});

describe("aggregate_table errors say what to send", () => {
  const CARDS = [
    "Section,Date,Merchant,Amount",
    "Card ending 4417,2026-03-01,Cafe,4.5",
    "Card ending 4417,2026-03-02,Books,48",
    "Card ending 9012,2026-03-04,Pharmacy,23.9",
    "Card ending 9012,2026-03-05,Electronics,1250",
  ].join("\n");

  const toolsFor = async () => {
    const store = new MemoryDocumentStore();
    await store.put(await ingestDocument({ id: "cards", name: "cards.csv", text: CARDS }));
    await store.put(await ingestDocument({ id: "guide", name: "guide.md", text: HANDBOOK }));
    await store.put(await ingestDocument({ id: "notes", name: "notes.txt", text: "Plain notes, no table." }));
    await store.put(await ingestDocument({ id: "statement", name: "s.xlsx", text: STATEMENT, format: "markdown" }));
    const tools = createDocumentTools({
      store,
      documentIds: ["cards", "guide", "notes", "statement"],
      budget: DEFAULT_BROWSER_BUDGET,
      hasTables: true,
    });
    return (args: Record<string, unknown>) => tools.execute("aggregate_table", { document_id: "cards", ...args });
  };

  it("for filters: a misnamed key, '==', an unknown op, a missing column, a filter that is no object", async () => {
    const run = await toolsFor();
    const filter = (given: unknown) => run({ metrics: ["sum:Amount"], filters: [given] });
    expect(await filter({ column: "Section", operator: "=", value: "Card ending 9012" })).toEqual({
      error:
        'Filter 1 has the key "operator" where "op" belongs. Send it as {"column":"Section","op":"=","value":"Card ending 9012"}.',
    });
    expect((await filter({ column: "Section", operator: "equals", value: "x" })).error).toBe(
      'Filter 1 has the key "operator" where "op" belongs. Send it as {"column":"Section","op":"equals","value":"x"}. The ops are: =, !=, >, >=, <, <=, contains, not_contains, starts_with, empty, not_empty.',
    );
    expect((await filter({ column: "Section", op: "=", val: "x" })).error).toBe(
      'Filter 1 has the key "val" where "value" belongs. Send it as {"column":"Section","op":"=","value":"x"}.',
    );
    expect((await filter({ field: "Section", operator: "=", value: "x" })).error).toBe(
      'Filter 1 has the keys "field", "operator", which a filter does not take, and lacks "column", "op". A filter\'s keys are "column", "op" and "value".',
    );
    expect((await filter({ op: "=" })).error).toBe('Filter 1 has no "column". A filter\'s keys are "column", "op" and "value".');
    expect((await filter({ column: "Section" })).error).toBe(
      'Filter 1 has no "op". The ops are: =, !=, >, >=, <, <=, contains, not_contains, starts_with, empty, not_empty.',
    );
    expect((await filter({ column: "Section", op: "equals", value: "x" })).error).toBe(
      'Filter 1 has the op "equals". The ops are: =, !=, >, >=, <, <=, contains, not_contains, starts_with, empty, not_empty.',
    );
    expect((await filter({ column: ["Section"], op: "=" })).error).toBe('Filter 1\'s "column" must be a column name, as a string.');
    expect((await filter("Section = 9012")).error).toBe(
      'Filter 1 is not an object. A filter\'s keys are "column", "op" and "value".',
    );
    expect((await filter({ column: "Amount", op: ">" })).error).toBe(
      'The filter on "Amount" with op ">" needs a value. The ops that take none are "empty" and "not_empty".',
    );
    // "==" is "=", and a key a filter does not take is let be when the filter is whole.
    const doubled = await filter({ column: "Section", op: "==", value: "card ending 9012", note: "mine" });
    expect(doubled).toMatchObject({ rows_matched: 2, groups: [{ values: { "sum:Amount": 1273.9 } }] });
  });

  it("for metrics, columns and tables: the valid ones are listed", async () => {
    const run = await toolsFor();
    expect((await run({ metrics: ["sum:Total"] })).error).toBe(
      'No column "Total" in this table. Its columns are: "Section", "Date", "Merchant", "Amount".',
    );
    expect((await run({ metrics: ["Amount"] })).error).toBe(
      'Metric "Amount" is a column with no op. Write the op, a colon and the column, as in "sum:Amount"; the ops are sum, avg, min, max and count_distinct. "count" alone counts rows.',
    );
    expect((await run({ metrics: ["sum"] })).error).toBe(
      'Metric "sum" needs a column after a colon: "sum:" and one of the columns "Section", "Date", "Merchant", "Amount".',
    );
    expect((await run({ metrics: ["total"] })).error).toBe(
      'Metric "total" is not "count" and has no colon. A metric is "count", or an op, a colon and a column; the ops are sum, avg, min, max and count_distinct.',
    );
    expect((await run({ metrics: ["count:Merchant"] })).error).toBe(
      'Metric "count:Merchant": "count" takes no column. Write "count" to count rows, or "count_distinct:Merchant" to count the column\'s different values.',
    );
    expect((await run({ metrics: ["total:Amount"] })).error).toBe(
      'Metric "total:Amount" has the op "total". The ops are sum, avg, min, max and count_distinct, as in "sum:Amount".',
    );
    expect((await run({ metrics: [{ op: "sum", column: "Amount" }] })).error).toBe(
      'metrics must be a list of strings, and item 1 is not a string. Write it as the string "sum:Amount".',
    );
    expect((await run({ metrics: [{ bad: true }] })).error).toBe("metrics must be a list of strings, and item 1 is not a string.");
    expect((await run({ table: 2 })).error).toBe('No table 2 in cards.csv: a CSV file is 1 table. Leave out "table", or pass 1.');
    expect((await run({ document_id: "guide", table: 3 })).error).toBe(
      'No table 3 in guide.md. It has 2 tables: table 1 (header on line 25: "Team", "Tickets", "Hours"); table 2 (header on line 53: "Service", "Port", "Owner"). Pass one of their numbers as "table".',
    );
    expect((await run({ document_id: "notes" })).error).toBe(
      'No table found in notes.txt. aggregate_table reads CSV files and pipe tables, whose lines start and end with "|".',
    );
  });

  it("for no rows: the column's values that contain an '=' value, or that none do", async () => {
    const run = await toolsFor();
    const near = await run({ metrics: ["sum:Amount"], filters: [{ column: "Section", op: "=", value: "9012" }] });
    expect(near).toMatchObject({ rows_matched: 0, groups: [] });
    expect(near.note).toBe('No row has "Section" = "9012". Values of "Section" that contain "9012": "Card ending 9012".');
    const none = await run({ metrics: ["count"], filters: [{ column: "Merchant", op: "=", value: "Garage" }] });
    expect(none.note).toBe('No row has "Merchant" = "Garage", and no value of "Merchant" contains "Garage".');
    // Each value is there, though no row has both: no note.
    const both = await run({
      metrics: ["count"],
      filters: [
        { column: "Section", op: "=", value: "Card ending 9012" },
        { column: "Merchant", op: "=", value: "Cafe" },
      ],
    });
    expect(both).toMatchObject({ rows_matched: 0 });
    expect(both.note).toBeUndefined();
  });

  it("returns what a filter compared a column with", async () => {
    const run = await toolsFor();
    const result = await run({ document_id: "statement", metrics: ["count"], filters: [{ column: "יתרה", op: ">", value: "חובה" }] });
    expect(result).toMatchObject({ rows_matched: 2, compared: [{ column: "יתרה", op: ">", with: "חובה" }] });
  });
});

describe("the reader reads every row as written", () => {
  it("in a text with more than 4,096 lines cut: every cut is numbered", () => {
    const line = "x".repeat(2_100);
    const { continued } = wrapLongLines(Array.from({ length: 4_200 }, () => line).join("\n"));
    expect(continued).toHaveLength(4_200);
    expect(continued?.slice(0, 2)).toEqual([2, 4]);
  });

  it("in a CSV of 6,000 rows: a value and the maximum after row 5,000", async () => {
    const lines = ["id,region,revenue"];
    for (let i = 1; i <= 6000; i++) lines.push(`${i},${["north", "south", "east"][i % 3]},${i === 5800 ? 99999 : 100 + (i % 50)}`);
    lines[5500] = "5500,Antarctica,120";
    const doc = await ingestDocument({ id: "big", name: "big.csv", text: lines.join("\n") });
    const [, region, revenue] = doc.meta.csvProfile!.columns;
    expect(doc.meta.csvProfile!.rowCount).toBe(6000);
    expect(region!.values).toContain("Antarctica");
    expect([revenue!.min, revenue!.max]).toEqual([100, 99999]);
    const result = await aggregateTable(doc, { metrics: ["max:revenue"], filters: [{ column: "region", op: "=", value: "antarctica" }] });
    expect(result.groups[0]).toMatchObject({ count: 1, lines: [5501] });
  });

  it("in a CSV line that ingest wrapped at 2,000 characters", async () => {
    const text = ["id,note,amount", `1,${"x".repeat(2500)},10`, "2,short,20", `3,"${"y".repeat(2100)}, quoted",30`].join("\n");
    const doc = await ingestDocument({ id: "w", name: "w.csv", text });
    expect(doc.meta.lineSplits).toEqual([3, 6]);
    expect(doc.meta.csvProfile).toMatchObject({ rowCount: 3, columnCount: 3 });
    expect(column(doc.meta.csvProfile!.columns, "amount")).toMatchObject({ type: "number", min: 10, max: 30 });
    const result = await aggregateTable(doc, { metrics: ["count", "sum:amount"] });
    // Each row at the line it starts on.
    expect(result.groups[0]).toMatchObject({ count: 3, values: { "sum:amount": 60 }, lines: [2, 4, 5] });
    expect(result.notNumbers).toEqual({});
  });

  it("in a pipe table whose delimiter row has 1 or 2 dashes", async () => {
    const text = ["# Items", "", "| item | qty |", "|-|-:|", "| a | 1 |", "| - | - |", "| b | 2 |", "", "| k | v |", "|:-|--|", "| x | 9 |"].join("\n");
    const doc = await ingestDocument({ id: "d", name: "d.md", text });
    // The row of "-" cells is no delimiter row: it is not under the header.
    expect(doc.meta.tables!.map((table) => [table.table, table.line, table.rows])).toEqual([[1, 3, 3], [2, 9, 1]]);
    expect(column(doc.meta.tables![1]!.columns, "v")).toMatchObject({ type: "number", min: 9, max: 9 });
    const result = await aggregateTable(doc, { table: 1, metrics: ["count"] });
    expect(result.groups[0]).toMatchObject({ count: 3, lines: [5, 6, 7] });
  });
});

describe("parseNumber", () => {
  it("reads the ways numbers are written, and no other text", () => {
    const cases: Array<[string, number | undefined]> = [
      ["1234", 1234], ["-12.5", -12.5], ["0012", 12], [".5", 0.5], ["+7", 7], ["1e3", 1000],
      ["1,234", 1234], ["1,234.50", 1234.5], ["1.234,50", 1234.5], ["12,50", 12.5], ["1 234", 1234], ["1'234.5", 1234.5],
      ["(12)", -12], ["(1,200.00)", -1200], ["$1,200", 1200], ["-$5", -5], ["€ 1.234,56", 1234.56], ["₪ 99", 99],
      ["USD 12.50", 12.5], ["12.50 USD", 12.5], ['99 ש"ח', 99], ["15%", 15],
      // Numbers grouped in thousands never start with 0: these have a decimal comma, or are no number.
      ["0,250", 0.25], ["-0,125", -0.125], ["(0,750)", -0.75], ["€ 0,500", 0.5],
      ["0,250,000", undefined], ["0.250,5", undefined], ["0 250", undefined], ["0'250", undefined],
      ["", undefined], ["-", undefined], ["N/A", undefined], ["abc", undefined], ["12 apples", undefined],
      ["2026-01-05", undefined], ["12:30", undefined], ["1 2", undefined],
    ];
    expect(cases.map(([text]) => [text, parseNumber(text)])).toEqual(cases);
  });

  it("adds up a column of weights under 1 with a decimal comma", async () => {
    const doc = await ingestDocument({ id: "kg", name: "weights.csv", text: "item;kg\na;0,250\nb;0,125\nc;0,750\nd;0,500\n" });
    expect(column(doc.meta.csvProfile!.columns, "kg")).toMatchObject({ type: "number", min: 0.125, max: 0.75 });
    const result = await aggregateTable(doc, { metrics: ["sum:kg"] });
    expect(result.groups[0]?.values).toEqual({ "sum:kg": 1.625 });
  });
});

describe("min and max", () => {
  const PRICES = ["item,price,size", "a,12,M", "b,-,L", "c,N/A,S", "d,7,XL", "e,30,M"].join("\n");

  it("are numbers in a column with numbers, and its text cells are counted as skipped", async () => {
    const doc = await ingestDocument({ id: "p", name: "p.csv", text: PRICES });
    const result = await aggregateTable(doc, { metrics: ["min:price", "max:price", "max:size"] });
    expect(result.groups[0]?.values).toEqual({ "min:price": 7, "max:price": 30, "max:size": "XL" });
    expect(result.notNumbers).toEqual({ "min:price": 2, "max:price": 2 });
  });
});

describe("aggregate_table's table", () => {
  const ITEMS = ["# Items", "", "| item | qty |", "| --- | --- |", "| a | 1 |", "| b | 2 |", "", "| k | v |", "| --- | --- |", "| x | 9 |"].join("\n");

  const toolsFor = async (...docs: StoredDocument[]) => {
    const store = new MemoryDocumentStore();
    for (const doc of docs) await store.put(doc);
    const tools = createDocumentTools({ store, documentIds: docs.map((doc) => doc.meta.id), budget: DEFAULT_BROWSER_BUDGET, hasTables: true });
    return (args: Record<string, unknown>) => tools.execute("aggregate_table", args);
  };

  it("is a number, or a name as the card writes it; other text names a file's only table", async () => {
    const run = await toolsFor(
      await ingestDocument({ id: "items", name: "items.md", text: ITEMS }),
      await ingestDocument({ id: "one", name: "one.md", text: "# Teams\n\n| team | n |\n| --- | --- |\n| a | 1 |\n| b | 2 |" }),
    );
    for (const table of [2, "2", "Table 2", "table 2", "#2", "T2"]) {
      expect(await run({ document_id: "items", table, metrics: ["max:v"] })).toMatchObject({ table: "Table 2", groups: [{ values: { "max:v": 9 } }] });
    }
    expect((await run({ document_id: "items", table: "Items", metrics: ["max:v"] })).error).toBe(
      'No table "Items" in items.md. It has 2 tables: table 1 (header on line 3: "item", "qty"); table 2 (header on line 8: "k", "v"). Pass one of their numbers as "table".',
    );
    expect(await run({ document_id: "one", table: "Teams", metrics: ["sum:n"] })).toMatchObject({ table: "Table 1", groups: [{ values: { "sum:n": 3 } }] });
  });

  it("is named when a column the request names is in another table", async () => {
    const run = await toolsFor(await ingestDocument({ id: "items", name: "items.md", text: ITEMS }));
    expect((await run({ document_id: "items", table: 1, metrics: ["max:v"] })).error).toBe(
      'No column "v" in this table. Its columns are: "item", "qty". Table 2 has it: pass its number as "table".',
    );
    expect((await run({ document_id: "items", group_by: ["k"], metrics: ["count"] })).error).toBe(
      'No column "k" in this table. Its columns are: "item", "qty". Table 2 has it: pass its number as "table".',
    );
  });
});

describe("aggregate_table's errors, for odd requests", () => {
  const CARDS = ["Section,Merchant,Amount", "Card 4417,Cafe,4.5", "Card 9012,Books,48"].join("\n");
  const run = async (args: Record<string, unknown>) => {
    const store = new MemoryDocumentStore();
    await store.put(await ingestDocument({ id: "cards", name: "cards.csv", text: CARDS }));
    const tools = createDocumentTools({ store, documentIds: ["cards"], budget: DEFAULT_BROWSER_BUDGET, hasTables: true });
    return tools.execute("aggregate_table", { document_id: "cards", ...args });
  };

  it("say what to write for a metric written backwards or as an object", async () => {
    expect((await run({ metrics: ["Amount:sum"] })).error).toBe(
      'Metric "Amount:sum" has the op "amount". The ops are sum, avg, min, max and count_distinct, as in "sum:Amount".',
    );
    const hint = 'metrics must be a list of strings, and item 1 is not a string. Write it as the string "sum:Amount".';
    expect((await run({ metrics: [{ column: "Amount", op: "sum" }] })).error).toBe(hint);
    expect((await run({ metrics: [{ name: "Total spend", op: "sum", column: "Amount" }] })).error).toBe(hint);
    // Which text is the column is not clear: no hint.
    expect((await run({ metrics: [{ op: "sum", label: "Total", of: "Amount" }] })).error).toBe(
      "metrics must be a list of strings, and item 1 is not a string.",
    );
  });

  it("take an op under a misnamed key as the op: 'not_empty' needs no value", async () => {
    expect((await run({ metrics: ["count"], filters: [{ column: "Merchant", operator: "not_empty" }] })).error).toBe(
      'Filter 1 has the key "operator" where "op" belongs. Send it as {"column":"Merchant","op":"not_empty"}.',
    );
  });
});

describe("the note of a result with no rows", () => {
  it("quotes values as they are, with no escapes", async () => {
    const store = new MemoryDocumentStore();
    await store.put(await ingestDocument({ id: "s", name: "s.csv", text: 'shop,amount\n"שופרסל בע""מ 1",10\n"שופרסל בע""מ 2",5' }));
    const tools = createDocumentTools({ store, documentIds: ["s"], budget: DEFAULT_BROWSER_BUDGET, hasTables: true });
    const result = await tools.execute("aggregate_table", { document_id: "s", metrics: ["count"], filters: [{ column: "shop", op: "=", value: "שופרסל" }] });
    expect(result.note).toBe('No row has "shop" = "שופרסל". Values of "shop" that contain "שופרסל": "שופרסל בע"מ 1", "שופרסל בע"מ 2".');
  });

  it("cuts long values, says how many more there are, and that 'contains' matches part of a value", async () => {
    const lines = ["id,memo,amount"];
    for (let i = 1; i <= 30; i++) lines.push(`${i},Customer asked for a refund of order ${i} after the parcel arrived damaged in transit,${i}`);
    const store = new MemoryDocumentStore();
    await store.put(await ingestDocument({ id: "z", name: "z.csv", text: lines.join("\n") }));
    const tools = createDocumentTools({ store, documentIds: ["z"], budget: DEFAULT_BROWSER_BUDGET, hasTables: true });
    const result = await tools.execute("aggregate_table", {
      document_id: "z",
      metrics: ["sum:amount"],
      filters: [{ column: "memo", op: "=", value: "refund" }],
    });
    const listed = Array.from({ length: 7 }, (_, at) => `"Customer asked for a refund of order ${at + 1} after the parcel arrived damaged in trans…"`);
    expect(result.note).toBe(
      `No row has "memo" = "refund". Values of "memo" that contain "refund": ${listed.join(", ")}, and 23 more. Long values are cut here: op "contains" matches part of a value.`,
    );
    expect(JSON.stringify(result).length).toBeLessThan(1_000);
  });
});

describe("the card's tables", () => {
  const prose = (count: number) => Array.from({ length: count }, (_, at) => `Paragraph ${at + 1}: keep the checklist current and note each change made.`);

  /** 12 tables of 20 rows and 8 columns, each under a heading. */
  const wide = () => {
    const parts: string[] = [];
    for (let t = 1; t <= 12; t++) {
      parts.push(`## Part ${t}`, "", ...prose(3), "", "| region | product | channel | units | revenue | cost | margin | notes |", "| --- | --- | --- | --- | --- | --- | --- | --- |");
      for (let r = 1; r <= 20; r++) {
        parts.push(`| ${["north", "south", "east", "west"][r % 4]} | ${["alpha", "beta", "gamma"][r % 3]} | ${["web", "store"][r % 2]} | ${r} | ${r * 10} | ${r * 7} | ${r * 3} | note ${r} for part ${t} |`);
      }
      parts.push("");
    }
    return parts.join("\n");
  };

  it("keep the first 10 tables of a file, count the rest, and show less as the window gets smaller", async () => {
    const doc = await ingestDocument({ id: "many", name: "many.md", text: wide() });
    expect([doc.meta.tables!.length, doc.meta.tableCount]).toEqual([10, 12]);
    // The card's lines from its first table to its outline.
    const tablesAt = (contextTokens: number) => {
      const lines = planDocuments([doc.meta], { ...DEFAULT_BROWSER_BUDGET, contextTokens }).cards.many!.split("\n");
      return lines.slice(lines.findIndex((line) => line.startsWith("Table 1 (")), lines.findIndex((line) => line.startsWith("Outline")));
    };
    expect(tablesAt(32_768).slice(0, 9)).toEqual([
      "Table 1 (lines 7-28, 20 rows, 8 cols):",
      '  region (string): "south", "east", "west", "north"',
      '  product (string): "beta", "gamma", "alpha"',
      '  channel (string): "store", "web"',
      "  units (number [1..20])",
      "  revenue (number [10..200])",
      "  cost (number [7..140])",
      "  ... +2 more columns",
      "Table 2 (lines 36-57, 20 rows, 8 cols):",
    ]);
    expect(tablesAt(32_768).at(-1)).toBe("... +9 more tables");
    expect(tablesAt(4_096)).toEqual([
      "Table 1 (lines 7-28, 20 rows, 8 cols): region, product, channel, units, revenue, cost, +2 more",
      "Table 2 (lines 36-57, 20 rows, 8 cols): region, product, channel, units, revenue, cost, +2 more",
      "Table 3 (lines 65-86, 20 rows, 8 cols): region, product, channel, units, revenue, cost, +2 more",
      "... +9 more tables",
    ]);
  });

  it("put a column name with a line break on one line", async () => {
    const rows = ['Date,"Amount\n(USD)",Branch'];
    for (let i = 1; i <= 30; i++) rows.push(`2024-01-${String(1 + (i % 28)).padStart(2, "0")},${i}.5,Main`);
    const card = renderCard((await ingestDocument({ id: "b", name: "b.csv", text: rows.join("\n") })).meta);
    expect(card).toContain("\n  Amount (USD) (number [1.5..30.5])\n");
  });

  it("cut a long column name and a long sample, and show a cell's quotes as they are", async () => {
    const callout = `${prose(30).join("\n")}\n\n| Note: this handbook replaces every earlier version, and each team must read the whole of it before the audit |\n| --- |\n| Ask the office for a copy. |\n`;
    const card = renderCard((await ingestDocument({ id: "c", name: "c.md", text: callout })).meta);
    expect(card).toContain('  Note: this handbook replaces every earlier version, and each… (string): "Ask the office for a copy."\n');

    const rows = ["id,text"];
    for (let i = 1; i <= 30; i++) rows.push(`${i},The quarterly report for the northern region shows item ${i}`);
    const report = await ingestDocument({ id: "r", name: "r.csv", text: rows.join("\n") });
    // All 30 cut to one sample: a cut sample is marked, and listed once.
    expect(column(report.meta.csvProfile!.columns, "text").samples).toEqual(["The quarterly report for the northern re…"]);
    expect(renderCard(report.meta)).toContain('  text (string, 30 distinct) e.g. "The quarterly report for the northern re…"\n');

    const firms = `${prose(30).join("\n")}\n\n| ספק | סכום |\n| --- | --- |\n| אלפא בע"מ | 10 |\n| בטא בע"מ | 20 |\n| גמא בע"מ | 30 |\n`;
    expect(renderCard((await ingestDocument({ id: "f", name: "f.md", text: firms })).meta)).toContain(
      '  ספק (string): "אלפא בע"מ", "בטא בע"מ", "גמא בע"מ"\n',
    );
  });

  it("are in the overview, which stays whole JSON when it must be short", async () => {
    const store = new MemoryDocumentStore();
    const text = wide();
    await store.put(await ingestDocument({ id: "many", name: "many.md", text }));
    await store.put(await ingestDocument({ id: "six", name: "six.md", text: text.slice(0, text.indexOf("## Part 7")) }));
    const tools = createDocumentTools({ store, documentIds: ["many", "six"], budget: DEFAULT_BROWSER_BUDGET, hasTables: true });
    for (const [id, count] of [["many", 12], ["six", 6]] as const) {
      for (const limit of [600, 900]) {
        const overview = await tools.execute("get_document_overview", { document_id: id }, { maxResultCharacters: limit });
        expect(overview.truncated).toBeUndefined();
        expect(JSON.stringify(overview).length).toBeLessThanOrEqual(limit);
        expect(overview.table_count).toBe(count);
        expect(overview.head).toBeDefined();
      }
    }
  });
});

describe("a file stored by an older version", () => {
  it("is stored again with its table profiles when a question loads it", async () => {
    const memo = await ingestDocument({ id: "memo", name: "memo.md", text: "# Memo\n\n| team | n |\n| --- | --- |\n| a | 1 |" });
    const { tables: _tables, ...oldMeta } = memo.meta;
    const store = new MemoryDocumentStore();
    await store.put({ ...memo, meta: oldMeta });
    const model: ModelAdapter = {
      id: "probe",
      capabilities: { contextTokens: 16_384, supportsTools: true },
      async send() {
        return { text: "Done.", calls: [] };
      },
    };
    await askWithHarness({ store, model, documentIds: ["memo"], messages: [{ role: "user", text: "Totals?" }] });
    expect((await store.getMeta("memo"))?.tables).toEqual(memo.meta.tables);
  });
});
