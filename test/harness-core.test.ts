import { describe, expect, it, vi } from "vitest";
import {
  buildCsvProfile,
  buildLogProfile,
  buildOutline,
  DEFAULT_BROWSER_BUDGET,
  detectFormat,
  estimateTokens,
  IndexedDbDocumentStore,
  ingestDocument,
  jsonBytes,
  levelOf,
  logTemplate,
  looksLikeLog,
  MemoryDocumentStore,
  numberedSize,
  planDocuments,
  renderCard,
  renderToolGuide,
  resolveBudget,
  utf8Bytes,
} from "../src/harness/index.js";

describe("tokens & budget", () => {
  it("weights digits, camelCase, punctuation, newlines, and non-ASCII scripts", () => {
    expect(estimateTokens("")).toBe(0);
    // Digits cost ~1.05 each -> 10 digits >= 10 tokens
    const digitsTokens = estimateTokens("0123456789");
    expect(digitsTokens).toBeGreaterThanOrEqual(10);
    expect(digitsTokens).toBeLessThanOrEqual(12);

    // camelCase splits cost more than a single lowercase word of similar length
    expect(estimateTokens("getUserAuthToken")).toBeGreaterThan(estimateTokens("getuserauthtoken"));

    // Non-ASCII Hebrew and CJK scripts are priced individually
    expect(estimateTokens("שלום עולם")).toBeGreaterThanOrEqual(4);
    expect(estimateTokens("数据库故障")).toBeGreaterThanOrEqual(4);

    // Byte helpers match UTF-8 / JSON serialization
    const enc = new TextEncoder();
    expect(utf8Bytes("hello שלום")).toBe(enc.encode("hello שלום").byteLength);
    expect(jsonBytes('a"b\nc')).toBe(enc.encode(JSON.stringify('a"b\nc')).byteLength);

    const numbered = numberedSize({
      estimatedTokens: 100,
      lines: 20,
      textBytes: 400,
      jsonBytes: 420,
    });
    expect(numbered.tokens).toBeGreaterThan(100);
    expect(numbered.bytes).toBeGreaterThan(420);
  });

  it("exposes 5,000-token DEFAULT_BROWSER_BUDGET and resolves limits safely", () => {
    expect(DEFAULT_BROWSER_BUDGET.inlineTokens).toBe(5_000);
    expect(DEFAULT_BROWSER_BUDGET.contextTokens).toBe(8_192);
    expect(DEFAULT_BROWSER_BUDGET.reservedTokens).toBe(2_048);
    expect(DEFAULT_BROWSER_BUDGET.toolResultCharacters).toBe(3_200);

    const def = resolveBudget();
    expect(def).toEqual(DEFAULT_BROWSER_BUDGET);

    // Tighter model limits scale down reserved/inline/mapChunkTokens safely
    const tight = resolveBudget({}, { contextTokens: 4_096 });
    expect(tight.contextTokens).toBe(4_096);
    expect(tight.inlineTokens).toBeLessThan(4_096);
    expect(tight.reservedTokens).toBeLessThan(4_096);
    expect(tight.mapChunkTokens).toBeLessThan(4_096);

    expect(() => resolveBudget({ inlineTokens: -5 })).toThrow();
  });
});

describe("planDocuments (5K inline-vs-card split)", () => {
  it("places <=5,000-token files inline smallest-first and >5,000-token files as compact cards", async () => {
    const tiny = await ingestDocument({
      id: "tiny",
      name: "tiny.txt",
      text: Array.from({ length: 15 }, (_, i) => `Line ${i + 1}: release note item`).join("\n"),
    });
    const medium = await ingestDocument({
      id: "medium",
      name: "medium.md",
      text: Array.from({ length: 80 }, (_, i) => `## Section ${i + 1}\nDetails for item ${i + 1} in guide.`).join("\n"),
    });
    const large = await ingestDocument({
      id: "large",
      name: "large.log",
      text: Array.from(
        { length: 450 },
        (_, i) => `2026-12-01T10:00:${String(i % 60).padStart(2, "0")}Z ERROR [svc-${i % 4}] request id=12345678-1234-1234-1234-1234567890ab ip=10.0.1.${i % 255} failed ms=${100 + i}`,
      ).join("\n"),
    });

    expect(tiny.meta.estimatedTokens).toBeLessThan(5_000);
    expect(medium.meta.estimatedTokens).toBeLessThan(5_000);
    expect(large.meta.estimatedTokens).toBeGreaterThan(5_000);

    const plan = planDocuments([large, medium, tiny], DEFAULT_BROWSER_BUDGET);

    expect(plan.inlineThreshold).toBe(5_000);
    expect(plan.inline.map((m) => m.id)).toEqual(["tiny", "medium"]); // smallest-first
    expect(plan.searchable.map((m) => m.id)).toEqual(["large"]);
    expect(plan.decisions.find((d) => d.documentId === "tiny")?.placement).toBe("inline");
    expect(plan.decisions.find((d) => d.documentId === "large")?.placement).toBe("card");

    const card = plan.cards["large"]!;
    expect(card).toContain("Large file: large.log");
    expect(card).toContain("NOT in context");
    expect(estimateTokens(card)).toBeLessThan(1_000);
    expect(estimateTokens(card)).toBeLessThan(large.meta.estimatedTokens * 0.1);

    const guide = renderToolGuide(plan.searchable, { hasTables: false, hasWholeRead: true });
    expect(estimateTokens(guide)).toBeLessThan(500);
    expect(guide).toContain("search_document");
    expect(guide).toContain("read_document");
  });

  it("renders CSV and code profiles inside compact cards", async () => {
    const csvDoc = await ingestDocument({
      id: "csv1",
      name: "metrics.csv",
      text: "region,quarter,revenue\nNA,Q1,1200\nEU,Q2,950\nAPAC,Q3,1500",
    });
    const card = renderCard(csvDoc.meta);
    expect(card).toContain("CSV (3 rows, 3 cols");
    expect(card).toContain("revenue (number");
  });
});

describe("ingest normalization & profiling", () => {
  it("strips BOM, ANSI escapes, invisible/bidi control chars and wraps lines >2,000 chars", async () => {
    const longBody = "word ".repeat(500); // 2,500 chars
    const raw = `\uFEFF\x1b[31mERROR\x1b[0m\u200B\u202E alert\r\n${longBody}\r\nthird line\n`;
    const doc = await ingestDocument({ id: "norm1", name: "dirty.txt", text: raw });

    expect(doc.text.startsWith("ERROR alert")).toBe(true);
    expect(doc.text).not.toContain("\x1b");
    expect(doc.text).not.toContain("\u200B");
    expect(doc.text).not.toContain("\u202E");
    expect(doc.text).not.toContain("\r");
    expect(doc.meta.wrappedLines).toBe(1);
    expect(doc.meta.lines).toBeGreaterThanOrEqual(4);
    for (const line of doc.text.split("\n")) {
      expect(line.length).toBeLessThanOrEqual(2_000);
    }
  });

  it("profiles logs, code symbols, markdown headings, and CSV tables", async () => {
    const logLines = [
      "2026-12-01T10:00:01Z INFO Service booted on 10.0.0.1:8080",
      "2026-12-01T10:00:02Z WARN Retrying connection 10.0.0.2:5432",
      '2026-12-01T10:01:03Z ERROR Failed request 550e8400-e29b-41d4-a716-446655440000 on "checkout" after 320ms',
      '2026-12-01T10:01:04Z ERROR Failed request 550e8400-e29b-41d4-a716-446655440001 on "checkout" after 410ms',
      "2026-12-01T10:02:05Z FATAL Primary DB failover triggered",
    ];
    expect(looksLikeLog(logLines)).toBe(true);
    expect(levelOf(logLines[4]!)).toBe("FATAL");
    expect(logTemplate(logLines[2]!)).toContain("<id>");
    expect(logTemplate(logLines[2]!)).toContain("<s>");
    expect(logTemplate(logLines[2]!)).toContain("<n>");

    const logProfile = buildLogProfile(logLines);
    expect(logProfile.levels.FATAL).toBe(1);
    expect(logProfile.levels.ERROR).toBe(2);
    expect(logProfile.topIssues[0]?.level).toBe("FATAL");
    expect(logProfile.topIssues[1]?.count).toBe(2);

    const tsLines = [
      "export interface Config { timeout: number; }",
      "export class Runner {",
      "  async defRun() {}",
      "}",
      "export async function startEngine(cfg: Config) {",
      "  return cfg;",
      "}",
    ];
    expect(detectFormat("engine.ts", tsLines)).toBe("code");
    const tsOutline = buildOutline(tsLines, "code");
    expect(tsOutline.some((e) => e.kind === "interface" && e.title.includes("Config"))).toBe(true);
    expect(tsOutline.some((e) => e.kind === "class" && e.title.includes("Runner"))).toBe(true);
    expect(tsOutline.some((e) => e.kind === "function" && e.title.includes("startEngine"))).toBe(true);

    const pyLines = ["class Worker:", "  async def process_batch(self):", "    pass"];
    const pyOutline = buildOutline(pyLines, "code");
    expect(pyOutline.map((e) => e.title)).toEqual(["class Worker", "def process_batch()"]);

    const csvProfile = buildCsvProfile([
      "date,region,amount,active",
      "2026-01-15,North,$120.50,true",
      "2026-01-16,South,$80.00,false",
    ]);
    expect(csvProfile).toBeDefined();
    expect(csvProfile?.rowCount).toBe(2);
    expect(csvProfile?.columns.map((c) => c.type)).toEqual(["date", "string", "number", "boolean"]);
  });
});

describe("MemoryDocumentStore & IndexedDbDocumentStore fallback", () => {
  it("stores, lists, reads line ranges, and deletes documents", async () => {
    for (const store of [new MemoryDocumentStore(), new IndexedDbDocumentStore("test-db")]) {
      const doc = await ingestDocument({
        id: "doc-1",
        name: "lines.txt",
        text: "alpha\nbeta\ngamma\ndelta\nepsilon",
      });
      await store.put(doc);

      expect((await store.list()).map((m) => m.id)).toEqual(["doc-1"]);
      expect((await store.getMeta("doc-1"))?.lines).toBe(5);
      expect(await store.readLines("doc-1", 2, 4)).toEqual(["beta", "gamma", "delta"]);
      expect(await store.readLines("doc-1", 4, 99)).toEqual(["delta", "epsilon"]);
      expect(await store.delete("doc-1")).toBe(true);
      expect(await store.get("doc-1")).toBeUndefined();
    }
  });

  // A full quota aborts the write transaction when it commits, with an "abort" event and no
  // "error" event. put() used to ignore "abort", so it never settled and the upload hung.
  it("rejects a write the browser aborts for a full quota, and does not serve it from the line cache", async () => {
    const quota = new DOMException("The quota has been exceeded.", "QuotaExceededError");
    type Handlers = { result?: unknown; onsuccess?: () => void; onerror?: () => void; onupgradeneeded?: () => void };
    type FakeTx = { error: DOMException | null; oncomplete?: () => void; onerror?: () => void; onabort?: () => void };
    const fakeIndexedDb = {
      open(): Handlers {
        const request: Handlers = {};
        request.result = {
          objectStoreNames: { contains: () => true },
          transaction(): FakeTx & { objectStore(): unknown } {
            const tx: FakeTx & { objectStore(): unknown } = {
              error: null,
              objectStore: () => ({
                put: () => ({}),
                get: () => {
                  const read: Handlers = {};
                  queueMicrotask(() => read.onsuccess?.());
                  return read;
                },
              }),
            };
            // Writes fail at commit: the transaction aborts with the quota error.
            setTimeout(() => {
              tx.error = quota;
              tx.onabort?.();
            }, 0);
            return tx;
          },
        };
        setTimeout(() => request.onsuccess?.(), 0);
        return request;
      },
    };
    vi.stubGlobal("indexedDB", fakeIndexedDb);
    try {
      const store = new IndexedDbDocumentStore("quota-test");
      const doc = await ingestDocument({ id: "big", name: "big.log", text: "alpha\nbeta" });
      await expect(store.put(doc)).rejects.toBe(quota);
      expect(await store.get("big")).toBeUndefined();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
