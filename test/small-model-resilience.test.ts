import { describe, expect, it } from "vitest";
import {
  askWithHarness,
  checkCitations,
  ingestDocument,
  maskToolRounds,
  MemoryDocumentStore,
  ModelRequestError,
  parseToolCallsFromText,
  repairJson,
  type Evidence,
  type ModelAdapter,
  type ModelMessage,
  type ModelReply,
  type ModelRequest,
} from "../src/harness/index.js";

describe("tool-parser.ts small-model resilience", () => {
  it("repairs trailing commas, single quotes, unquoted keys, and Python literals", () => {
    const raw = "{ query: 'FATAL', mode: 'exact', case_sensitive: True, extra: None, }";
    const { value, repaired } = repairJson(raw);
    expect(repaired).toBe(true);
    expect(value).toEqual({
      query: "FATAL",
      mode: "exact",
      case_sensitive: true,
      extra: null,
    });
  });

  it("parses <tool_call>, fenced JSON, and raw JSON tool calls with repair flags", () => {
    const xmlRes = parseToolCallsFromText(
      `Let me check.\n<tool_call>\n{ name: 'search_document', arguments: { document_id: 'doc1', query: 'ERROR', } }\n</tool_call>`,
    );
    expect(xmlRes.calls.length).toBe(1);
    expect(xmlRes.calls[0]?.name).toBe("search_document");
    expect(xmlRes.calls[0]?.source).toBe("xml_tag");
    expect(xmlRes.calls[0]?.repaired).toBe(true);
    expect(xmlRes.calls[0]?.args).toEqual({ document_id: "doc1", query: "ERROR" });
    expect(xmlRes.cleanedText).toBe("Let me check.");

    const fencedRes = parseToolCallsFromText(
      "```json\n{\"name\": \"read_document\", \"arguments\": {\"document_id\": \"doc1\", \"start_line\": -20}}\n```",
    );
    expect(fencedRes.calls.length).toBe(1);
    expect(fencedRes.calls[0]?.name).toBe("read_document");
    expect(fencedRes.calls[0]?.source).toBe("fenced_json");
    expect(fencedRes.calls[0]?.args.start_line).toBe(-20);

    const rawRes = parseToolCallsFromText(
      `Calling {"name": "get_document_overview", "arguments": {"document_id": "doc1"}}`,
    );
    expect(rawRes.calls.length).toBe(1);
    expect(rawRes.calls[0]?.source).toBe("raw_json");
  });
});

describe("maskToolRounds deterministic stand-in masking", () => {
  it("masks rounds older than keepFullRounds with compact structured pointers preserving line ranges", () => {
    const bigLines = Array.from({ length: 40 }, (_, i) => `${i + 1}| log line ${i + 1} with extra details payload`).join("\n");
    const makeReadRound = (start: number, end: number): ModelMessage => ({
      role: "tools",
      calls: [{ id: `c${start}`, name: "read_document", args: { document_id: "d1", start_line: start, end_line: end } }],
      answers: [
        {
          call: { id: `c${start}`, name: "read_document", args: { document_id: "d1", start_line: start, end_line: end } },
          result: { document: "app.log", lines: `${start}-${end}`, total_lines: 500, content: bigLines },
        },
      ],
    });

    const messages: ModelMessage[] = [
      { role: "user", parts: [{ text: "Find root cause" }] },
      makeReadRound(1, 40),
      makeReadRound(41, 80),
      makeReadRound(81, 120),
    ];

    const masked = maskToolRounds(messages, 2);
    expect(masked.roundsMasked).toBe(1);
    expect(masked.tokensFreed).toBeGreaterThan(0);

    const firstRound = masked.messages[1];
    expect(firstRound?.role).toBe("tools");
    if (firstRound?.role === "tools") {
      expect(firstRound.answers[0]?.result.dropped).toBe(true);
      expect(firstRound.answers[0]?.result.lines).toBe("1-40");
    }

    // Latest 2 rounds stay intact
    const secondRound = masked.messages[2];
    if (secondRound?.role === "tools") {
      expect(secondRound.answers[0]?.result.dropped).toBeUndefined();
      expect(secondRound.answers[0]?.result.content).toBe(bigLines);
    }
  });
});

describe("citations verification", () => {
  it("verifies supported and unsupported line citations against evidence", () => {
    const evidence: Evidence[] = [
      {
        tool: "read_document",
        documentId: "doc-log",
        document: "prod-outage.log",
        lines: [[420, 440]],
      },
    ];
    const report = checkCitations(
      "Failover started at (prod-outage.log L425-L430), and unrelated line (prod-outage.log L999).",
      evidence,
      { "doc-log": "prod-outage.log" },
    );

    expect(report.checked).toBe(2);
    expect(report.supported).toBe(1);
    expect(report.unsupported).toEqual([{ document: "prod-outage.log", line: 999 }]);
  });
});

describe("askWithHarness resilience (nudge retry, dedup pointer, overflow recovery)", () => {
  it("retries once when small model produces an empty or malformed turn", async () => {
    const store = new MemoryDocumentStore();
    const bigText = Array.from({ length: 450 }, (_, i) => `2026-12-01T10:00:00Z INFO line ${i + 1} payload`).join("\n");
    const doc = await ingestDocument({ id: "big1", name: "big.log", text: bigText });
    await store.put(doc);

    let callIdx = 0;
    const adapter: ModelAdapter = {
      id: "fake-nudge",
      capabilities: { contextTokens: 8_192, supportsTools: true },
      async send(req: ModelRequest): Promise<ModelReply> {
        callIdx++;
        if (callIdx === 1) {
          // Empty reply triggers 1-retry nudge
          return { text: "", calls: [], finish: "empty" };
        }
        if (callIdx === 2) {
          const lastUser = req.messages.at(-1);
          expect(lastUser?.role).toBe("user");
          return {
            text: '<tool_call>{"name":"read_document","arguments":{"document_id":"big1","start_line":1,"end_line":5}}</tool_call>',
            calls: [],
          };
        }
        return { text: "Checked lines (big.log L1-L5).", calls: [] };
      },
    };

    const res = await askWithHarness({
      store,
      model: adapter,
      documentIds: ["big1"],
      messages: [{ role: "user", text: "Check head" }],
    });

    expect(res.answered).toBe(true);
    expect(res.events.some((e) => e.type === "nudge_retry" && e.reason === "empty")).toBe(true);
    expect(res.citations.supported).toBe(1);
  });

  it("retries once when small model produces a malformed_call turn", async () => {
    const store = new MemoryDocumentStore();
    const bigText = Array.from({ length: 450 }, (_, i) => `2026-12-01T10:00:00Z INFO line ${i + 1} payload`).join("\n");
    const doc = await ingestDocument({ id: "big1b", name: "malformed.log", text: bigText });
    await store.put(doc);

    let callIdx = 0;
    const adapter: ModelAdapter = {
      id: "fake-malformed",
      capabilities: { contextTokens: 8_192, supportsTools: true },
      async send(): Promise<ModelReply> {
        callIdx++;
        if (callIdx === 1) {
          return {
            text: "",
            calls: [{ name: "search_document", args: {}, problem: "Malformed JSON arguments" }],
            finish: "malformed_call",
          };
        }
        if (callIdx === 2) {
          return {
            text: "",
            calls: [{ name: "read_document", args: { document_id: "big1b", start_line: 1, end_line: 3 } }],
          };
        }
        return { text: "Verified after nudge (malformed.log L1-L3).", calls: [] };
      },
    };

    const res = await askWithHarness({
      store,
      model: adapter,
      documentIds: ["big1b"],
      messages: [{ role: "user", text: "Check head" }],
    });

    expect(res.answered).toBe(true);
    expect(res.events.some((e) => e.type === "nudge_retry" && e.reason === "malformed_call")).toBe(true);
    expect(res.citations.supported).toBe(1);
  });

  it("returns same_as_tool_turn dedup pointer on repeated identical tool calls", async () => {
    const store = new MemoryDocumentStore();
    const bigText = Array.from({ length: 450 }, (_, i) => `2026-12-01T10:00:00Z INFO line ${i + 1} payload`).join("\n");
    const doc = await ingestDocument({ id: "big2", name: "dup.log", text: bigText });
    await store.put(doc);

    let turn = 0;
    const adapter: ModelAdapter = {
      id: "fake-dedup",
      capabilities: { contextTokens: 8_192, supportsTools: true },
      async send(): Promise<ModelReply> {
        turn++;
        if (turn === 1 || turn === 2) {
          return {
            text: "",
            calls: [{ name: "read_document", args: { document_id: "big2", start_line: 10, end_line: 20 } }],
          };
        }
        return { text: "Done reading (dup.log L10-L20).", calls: [] };
      },
    };

    const res = await askWithHarness({
      store,
      model: adapter,
      documentIds: ["big2"],
      messages: [{ role: "user", text: "Read lines 10-20" }],
    });

    expect(res.steps.length).toBe(2);
    expect(res.steps[0]?.deduped).toBeUndefined();
    expect(res.steps[1]?.deduped).toBe(true);
    expect(res.steps[1]?.sameAsToolTurn).toBe(1);
    expect(res.steps[1]?.result?.already_shown).toBe(true);
    expect(res.steps[1]?.result?.same_as_tool_turn).toBe(1);
  });

  it("recovers from context_overflow by masking older rounds and retrying", async () => {
    const store = new MemoryDocumentStore();
    const bigText = Array.from(
      { length: 450 },
      (_, i) => `2026-12-01T10:00:00Z INFO line ${i + 1} detailed payload with extra tokens for masking test`,
    ).join("\n");
    const doc = await ingestDocument({ id: "big3", name: "overflow.log", text: bigText });
    await store.put(doc);

    let reqCount = 0;
    let simulatedOverflowOnce = false;
    const adapter: ModelAdapter = {
      id: "fake-overflow",
      capabilities: { contextTokens: 8_192, supportsTools: true },
      async send(req: ModelRequest): Promise<ModelReply> {
        reqCount++;
        if (reqCount === 1) {
          return {
            text: "",
            calls: [{ name: "read_document", args: { document_id: "big3", start_line: 1, end_line: 25 } }],
          };
        }
        if (reqCount === 2) {
          return {
            text: "",
            calls: [{ name: "read_document", args: { document_id: "big3", start_line: 26, end_line: 50 } }],
          };
        }
        // On turn 3, before overflow recovery, round 1 is still unmasked because keepFullRounds=2.
        const hasUnmaskedRound1 = req.messages.some(
          (m) => m.role === "tools" && m.answers.some((a) => a.result.lines === "1-25" && a.result.dropped !== true),
        );
        if (!simulatedOverflowOnce && hasUnmaskedRound1) {
          simulatedOverflowOnce = true;
          throw new ModelRequestError("maximum context length is 8192 tokens, input token count is 9000", 400);
        }
        return { text: "Recovered and answered from (overflow.log L1-L25).", calls: [] };
      },
    };

    const res = await askWithHarness({
      store,
      model: adapter,
      documentIds: ["big3"],
      keepFullRounds: 2,
      messages: [{ role: "user", text: "Inspect and recover" }],
    });

    expect(res.answered).toBe(true);
    expect(simulatedOverflowOnce).toBe(true);
    expect(
      res.events.some((e) => e.type === "overflow_recovery" && e.strategy === "mask_rounds" && e.newKeepFullRounds === 1),
    ).toBe(true);
  });

  it("recovers from context_overflow via shrink_results when keepFullRounds is 0", async () => {
    const store = new MemoryDocumentStore();
    const bigText = Array.from(
      { length: 450 },
      (_, i) => `2026-12-01T10:00:00Z INFO line ${i + 1} detailed payload with extra tokens for shrink test`,
    ).join("\n");
    const doc = await ingestDocument({ id: "big4", name: "shrink.log", text: bigText });
    await store.put(doc);

    let reqCount = 0;
    let overflowed = false;
    const adapter: ModelAdapter = {
      id: "fake-shrink",
      capabilities: { contextTokens: 8_192, supportsTools: true },
      async send(): Promise<ModelReply> {
        reqCount++;
        if (reqCount === 1) {
          return {
            text: "",
            calls: [{ name: "read_document", args: { document_id: "big4", start_line: 1, end_line: 30 } }],
          };
        }
        if (reqCount === 2 && !overflowed) {
          overflowed = true;
          throw new ModelRequestError("prompt is too long: 9500 tokens", 400);
        }
        return { text: "Shrunk and answered from (shrink.log L1-L10).", calls: [] };
      },
    };

    const res = await askWithHarness({
      store,
      model: adapter,
      documentIds: ["big4"],
      keepFullRounds: 0,
      messages: [{ role: "user", text: "Inspect and shrink" }],
    });

    expect(res.answered).toBe(true);
    expect(overflowed).toBe(true);
    expect(res.events.some((e) => e.type === "overflow_recovery" && e.strategy === "shrink_results")).toBe(true);
  });
});
