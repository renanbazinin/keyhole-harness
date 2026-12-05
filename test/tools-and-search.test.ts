import { describe, expect, it } from "vitest";
import {
  aggregateTable,
  analyzeWholeDocument,
  createDocumentTools,
  DEFAULT_BROWSER_BUDGET,
  ingestDocument,
  MemoryDocumentStore,
  searchDocument,
  TOOL_NAMES,
} from "../src/harness/index.js";

describe("search_document", () => {
  it("supports exact, regex, keywords BM25, wholeWord, order='last', paging cursor, and auto-context boost", async () => {
    const lines: string[] = [];
    for (let i = 1; i <= 40; i++) {
      lines.push(`2026-12-01T10:00:${String(i % 60).padStart(2, "0")}Z INFO routine heartbeat ${i}`);
    }
    lines[19] = "2026-12-01T10:00:20Z FATAL database primary failover node=db-02";
    lines.push("2026-12-01T10:01:01Z ERROR timeout on upstream billing service");
    lines.push("2026-12-01T10:01:02Z ERROR timeout on upstream auth service");
    lines.push("2026-12-01T10:01:03Z ERROR timeout on upstream cart service");
    lines.push("2026-12-01T10:01:04Z INFO service recovered");
    lines.push("2026-12-01T10:01:05Z WARN err vs error check");

    const doc = await ingestDocument({
      id: "log-1",
      name: "app.log",
      text: lines.join("\n"),
    });

    // Exact search with single match triggers auto-context boost up to 15 lines
    const fatalRes = await searchDocument(doc, { query: "FATAL", mode: "exact" });
    expect(fatalRes.totalMatchingLines).toBe(1);
    expect(fatalRes.autoContextBoosted).toBe(true);
    expect(fatalRes.effectiveContextLines).toBe(15);
    expect(fatalRes.matches?.[0]?.line).toBe(20);
    expect(fatalRes.matches?.[0]?.before?.length).toBe(15);
    expect(fatalRes.matches?.[0]?.after?.length).toBe(15);

    // Whole word exact search avoids matching "error" inside "errors" or "err"
    const wholeErr = await searchDocument(doc, {
      query: "err",
      mode: "exact",
      wholeWord: true,
    });
    expect(wholeErr.totalMatchingLines).toBe(1);
    expect(wholeErr.matches?.[0]?.line).toBe(45);

    // Paging cursor (nextFromLine) & fromLine/toLine
    const page1 = await searchDocument(doc, {
      query: "timeout on upstream",
      mode: "exact",
      maxResults: 2,
    });
    expect(page1.totalMatchingLines).toBe(3);
    expect(page1.matches?.length).toBe(2);
    expect(page1.nextFromLine).toBe(43);

    const page2 = await searchDocument(doc, {
      query: "timeout on upstream",
      mode: "exact",
      fromLine: page1.nextFromLine,
      maxResults: 2,
    });
    expect(page2.totalMatchingLines).toBe(1);
    expect(page2.matches?.[0]?.line).toBe(43);

    // order: "last" returns trailing matches
    const lastRes = await searchDocument(doc, {
      query: "INFO",
      mode: "exact",
      order: "last",
      maxResults: 2,
    });
    expect(lastRes.matches?.map((m) => m.line)).toEqual([40, 44]);

    // Regex search + unsafe regex guard
    const regexRes = await searchDocument(doc, {
      query: "upstream (billing|cart)",
      mode: "regex",
    });
    expect(regexRes.totalMatchingLines).toBe(2);
    await expect(searchDocument(doc, { query: "(a+)+b", mode: "regex" })).rejects.toThrow(/nested quantifier/i);

    // Keywords BM25 mode ranks passage containing query terms highest
    const kwRes = await searchDocument(doc, {
      query: "primary failover database",
      mode: "keywords",
      maxResults: 3,
    });
    expect(kwRes.passages?.length).toBeGreaterThan(0);
    expect(kwRes.passages?.[0]?.text).toContain("failover");
  });

  it("supports group_by hour, shape, and regex capture", async () => {
    const log = [
      '2026-12-01T08:10:00Z ERROR [PAY-101] failed for 10.0.0.1 after 120ms',
      '2026-12-01T08:45:00Z ERROR [PAY-101] failed for 10.0.0.2 after 250ms',
      '2026-12-01T09:15:00Z ERROR [PAY-202] failed for 10.0.0.3 after 300ms',
      '2026-12-01T09:20:00Z ERROR timeout contacting redis at 10.0.0.4',
    ].join("\n");

    const doc = await ingestDocument({ id: "grp-log", name: "grp.log", text: log });

    const byHour = await searchDocument(doc, {
      query: "ERROR",
      mode: "exact",
      groupBy: "hour",
    });
    expect(byHour.totalMatchingLines).toBe(4);
    expect(byHour.groups?.groups.map((g) => [g.key, g.count])).toEqual([
      ["2026-12-01 08:00", 2],
      ["2026-12-01 09:00", 2],
    ]);

    const byShape = await searchDocument(doc, {
      query: "ERROR",
      mode: "exact",
      groupBy: "shape",
    });
    expect(byShape.groups?.totalGroups).toBe(2);
    expect(byShape.groups?.groups[0]?.count).toBe(3);

    const byCapture = await searchDocument(doc, {
      query: "\\[(PAY-\\d+)\\]",
      mode: "regex",
      groupBy: "capture",
    });
    expect(byCapture.totalMatchingLines).toBe(3);
    expect(byCapture.groups?.groups.map((g) => [g.key, g.count])).toEqual([
      ["PAY-101", 2],
      ["PAY-202", 1],
    ]);
  });
});

describe("read_document & negative start_line tailing", () => {
  it("reads explicit ranges and tails last N lines when start_line is negative", async () => {
    const store = new MemoryDocumentStore();
    const doc = await ingestDocument({
      id: "tail-doc",
      name: "events.log",
      text: Array.from({ length: 20 }, (_, i) => `event-${i + 1}`).join("\n"),
    });
    await store.put(doc);

    const tools = createDocumentTools({
      store,
      documentIds: ["tail-doc"],
      budget: DEFAULT_BROWSER_BUDGET,
    });

    const tail = await tools.execute(TOOL_NAMES.read, { document_id: "tail-doc", start_line: -3 });
    expect(tail.lines).toBe("18-20");
    expect(tail.tailed).toBe(true);
    expect(String(tail.content)).toContain("18| event-18");
    expect(String(tail.content)).toContain("20| event-20");

    const range = await tools.execute(TOOL_NAMES.read, {
      document_id: "tail-doc",
      start_line: 2,
      end_line: 4,
    });
    expect(range.lines).toBe("2-4");
    expect(String(range.content)).toBe("2| event-2\n3| event-3\n4| event-4");
  });

  it("keeps get_document_overview structured fields intact within 3,200 chars on a large log", async () => {
    const store = new MemoryDocumentStore();
    const lines = Array.from({ length: 500 }, (_, i) =>
      i % 25 === 0
        ? `2026-12-01T10:${String(Math.floor(i / 60)).padStart(2, "0")}:${String(i % 60).padStart(2, "0")}Z ERROR upstream service request timeout after ${120 + i}ms to 10.0.1.${(i % 20) + 1} trace=req-${i}-long-identifier-padding-text-to-exceed-limit`
        : `2026-12-01T10:${String(Math.floor(i / 60)).padStart(2, "0")}:${String(i % 60).padStart(2, "0")}Z INFO handled GET /api/v2/orders/${i} status=200 latency_ms=14 region=eu-west-1 worker=api-pod-${i % 8} request_id=req_${i}_abcdef1234567890`,
    );
    const doc = await ingestDocument({
      id: "large-log",
      name: "large-app.log",
      text: lines.join("\n"),
    });
    await store.put(doc);

    const tools = createDocumentTools({
      store,
      documentIds: ["large-log"],
      budget: DEFAULT_BROWSER_BUDGET,
    });

    const ov = await tools.execute(TOOL_NAMES.overview, { document_id: "large-log" });
    expect(ov.truncated).toBeUndefined();
    expect(ov.document).toBe("large-app.log");
    expect(ov.lines).toBe(500);
    expect(typeof ov.estimated_tokens).toBe("number");
    expect(ov.log_profile).toBeDefined();
    expect(Array.isArray(ov.head)).toBe(true);
    expect((ov.head as string[]).length).toBeGreaterThanOrEqual(2);
    expect(Array.isArray(ov.tail)).toBe(true);
    expect((ov.tail as string[]).length).toBeGreaterThanOrEqual(2);
    expect(JSON.stringify(ov).length).toBeLessThanOrEqual(DEFAULT_BROWSER_BUDGET.toolResultCharacters);
  });
});

describe("aggregate_table", () => {
  it("computes exact sums, averages, min/max, count_distinct, filters, and group_by on CSV and Markdown tables", async () => {
    const csv = [
      "date,region,product,revenue,units",
      "2026-01-10,NA,Widget,$100.50,2",
      "2026-01-12,NA,Gadget,$200.00,4",
      "2026-02-05,EU,Widget,$150.50,3",
      "2026-02-18,EU,Widget,$50.00,1",
    ].join("\n");

    const csvDoc = await ingestDocument({ id: "sales", name: "sales.csv", text: csv });

    const byRegion = await aggregateTable(csvDoc, {
      groupBy: ["region"],
      metrics: ["count", "sum:revenue", "avg:units", "min:revenue", "max:revenue", "count_distinct:product"],
      orderBy: "key",
    });
    expect(byRegion.rowsMatched).toBe(4);
    expect(byRegion.groups.map((g) => g.key.region)).toEqual(["EU", "NA"]);
    expect(byRegion.groups[0]?.values["sum:revenue"]).toBe(200.5);
    expect(byRegion.groups[0]?.values["avg:units"]).toBe(2);
    expect(byRegion.groups[0]?.values["count_distinct:product"]).toBe(1);
    expect(byRegion.groups[1]?.values["sum:revenue"]).toBe(300.5);
    expect(byRegion.groups[1]?.values["count_distinct:product"]).toBe(2);

    const filtered = await aggregateTable(csvDoc, {
      filters: [{ column: "product", op: "=", value: "Widget" }],
      groupBy: ["date:month"],
      metrics: ["sum:revenue"],
      orderBy: "key",
    });
    expect(filtered.rowsMatched).toBe(3);
    expect(filtered.groups.map((g) => [g.key["date:month"], g.values["sum:revenue"]])).toEqual([
      ["2026-01", 100.5],
      ["2026-02", 200.5],
    ]);

    const md = [
      "# Report",
      "| team | score |",
      "| --- | --- |",
      "| alpha | 10 |",
      "| beta | 25 |",
      "| alpha | 15 |",
    ].join("\n");
    const mdDoc = await ingestDocument({ id: "md-tbl", name: "report.md", text: md });
    const mdAgg = await aggregateTable(mdDoc, { groupBy: ["team"], metrics: ["sum:score"] });
    expect(mdAgg.groups[0]?.key.team).toBe("alpha");
    expect(mdAgg.groups[0]?.values["sum:score"]).toBe(25);
    expect(mdAgg.groups[1]?.values["sum:score"]).toBe(25);
  });
});

describe("analyze_whole_document", () => {
  it("places <part> content first before task, supports lines_matching filter-then-map, and verifies items quotes", async () => {
    const doc = await ingestDocument({
      id: "notes",
      name: "notes.txt",
      text: [
        "1. Intro line",
        "2. ACTION: rotate API key by Friday",
        "3. Random filler line",
        "4. ACTION: enable failover alert",
        "5. Closing line",
      ].join("\n"),
    });

    const prompts: string[] = [];
    const itemsRes = await analyzeWholeDocument({
      document: doc,
      task: "Extract every ACTION line",
      output: "items",
      labels: ["action"],
      linesMatching: { query: "ACTION:", mode: "exact", context_lines: 0 },
      budget: DEFAULT_BROWSER_BUDGET,
      generate: async ({ prompt }) => {
        prompts.push(prompt);
        // Verify stable content-first prefix: <part> appears before Task:
        expect(prompt.indexOf("<part>")).toBeGreaterThan(-1);
        expect(prompt.indexOf("</part>")).toBeLessThan(prompt.indexOf("Task:"));

        // Return 2 valid verified items and 1 hallucinated quote / wrong line
        return [
          '{"line": 2, "label": "action", "value": "rotate key", "quote": "ACTION: rotate API key by Friday"}',
          '{"line": 4, "label": "action", "value": "failover", "quote": "ACTION: enable failover alert"}',
          '{"line": 2, "label": "action", "value": "fake", "quote": "words not on that line"}',
        ].join("\n");
      },
    });

    expect(prompts.length).toBe(1);
    expect("items" in itemsRes).toBe(true);
    if ("items" in itemsRes) {
      expect(itemsRes.linesConsidered).toBe(2);
      expect(itemsRes.items.length).toBe(2);
      expect(itemsRes.unverified).toBe(1);
      expect(itemsRes.countsByLabel.action).toBe(2);
    }
  });
});
