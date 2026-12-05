// From the Studio's test/custom-tools-and-config.test.ts (tiny-harness-studio at 12757f9): the cases that test only the harness.
import { describe, expect, it } from "vitest";
import {
  askWithHarness,
  ingestDocument,
  MemoryDocumentStore,
  type ModelAdapter,
  type ModelRequest,
} from "../src/harness/index.js";
import {
  buildCustomExtraTools,
  isValidCustomToolName,
  type CustomToolSpec,
} from "../src/sandbox/custom-tools.js";

// The Studio's example tools, copied from its src/state/types.ts: the cases below build their specs
// from them.
const CUSTOM_TOOL_TEMPLATES: ReadonlyArray<Omit<CustomToolSpec, "id" | "enabled">> = [
  {
    name: "calc_expression",
    description: "Safely evaluate a JavaScript math or date calculation expression and return the value.",
    argName: "expression",
    argDescription: "Math expression or short JS calculation using `input`, e.g. '(3577100 / 1220).toFixed(2)'.",
    code: [
      "const expr = String(input ?? '').trim();",
      "if (!expr) throw new Error('expression is required');",
      "// Evaluate pure arithmetic or JSON expressions safely inside the worker",
      "const fn = new Function('return (' + expr + ')');",
      "return { expression: expr, value: fn() };",
    ].join("\n"),
  },
  {
    name: "extract_emails_urls",
    description: "Extract unique email addresses, IPv4 addresses, and URLs from a text snippet.",
    argName: "text",
    argDescription: "Text snippet to scan for emails, IPs, and URLs.",
    code: [
      "const src = String(input ?? '');",
      "const emails = [...new Set(src.match(/[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}/g) ?? [])];",
      "const urls = [...new Set(src.match(/https?:\\/\\/[^\\s)\"'>]+/g) ?? [])];",
      "const ips = [...new Set(src.match(/\\b(?:\\d{1,3}\\.){3}\\d{1,3}\\b/g) ?? [])];",
      "return { emails, urls, ips };",
    ].join("\n"),
  },
];

describe("custom Nerd-Mode tools & advanced config", () => {
  it("validates tool names, filters disabled/duplicate custom tools, and builds declarations", async () => {
    expect(isValidCustomToolName("calc_expression")).toBe(true);
    expect(isValidCustomToolName("my_tool_2")).toBe(true);
    expect(isValidCustomToolName("BadName")).toBe(false);
    expect(isValidCustomToolName("1bad")).toBe(false);
    expect(isValidCustomToolName("a")).toBe(false);

    const specs: CustomToolSpec[] = [
      {
        id: "1",
        ...CUSTOM_TOOL_TEMPLATES[0]!,
        enabled: true,
      },
      {
        id: "2",
        ...CUSTOM_TOOL_TEMPLATES[1]!,
        enabled: false,
      },
      {
        id: "3",
        ...CUSTOM_TOOL_TEMPLATES[0]!,
        enabled: true, // duplicate name
      },
      {
        id: "4",
        name: "Invalid Name!",
        description: "bad",
        argName: "x",
        argDescription: "x",
        code: "return input;",
        enabled: true,
      },
    ];

    const built = buildCustomExtraTools(specs);
    expect(built.length).toBe(1);
    const tool = built[0]!;
    expect(tool.declaration.name).toBe("calc_expression");
    expect(tool.describe?.({ expression: "2 + 2" })).toContain("calc_expression");

    // In Node (no Worker), execution returns structured error cleanly
    const res = await tool.execute({ expression: "2 + 2" }, {});
    expect(res.ok).toBe(false);
    expect(String(res.error)).toContain("Web Worker JS sandbox is unavailable");
  });

  it("wires custom system prompt, wholeDocumentAnalysis=false, budget overrides, and custom extraTools into askWithHarness", async () => {
    const store = new MemoryDocumentStore();
    const bigText = Array.from({ length: 400 }, (_, i) => `Line ${i + 1}: item=${i} value=${i * 10}`).join("\n");
    const doc = await ingestDocument({
      id: "big-doc",
      name: "big-data.log",
      text: bigText,
    });
    await store.put(doc);

    const customTools = buildCustomExtraTools([
      {
        id: "ct-1",
        ...CUSTOM_TOOL_TEMPLATES[0]!,
        enabled: true,
      },
    ]);

    let capturedReq: ModelRequest | undefined;
    const fakeModel: ModelAdapter = {
      id: "nerd-config-probe",
      capabilities: { contextTokens: 16_384, supportsTools: true },
      generateText: async () => "summary",
      async send(req: ModelRequest) {
        capturedReq = req;
        return { text: "Direct check complete.", calls: [] };
      },
    };

    const res = await askWithHarness({
      store,
      model: fakeModel,
      documentIds: ["big-doc"],
      system: "CUSTOM NERD PERSONA: always be terse.",
      wholeDocumentAnalysis: false,
      budget: {
        inlineTokens: 5_000,
        contextTokens: 16_384,
        reservedTokens: 3_072,
        toolResultCharacters: 1_800,
      },
      limits: {
        callsPerTurn: 3,
      },
      extraTools: customTools,
      messages: [{ role: "user", text: "Hello" }],
    });

    expect(res.answered).toBe(true);
    expect(res.budget.reservedTokens).toBe(3_072);
    expect(res.budget.toolResultCharacters).toBe(1_800);
    expect(capturedReq?.system).toContain("CUSTOM NERD PERSONA: always be terse.");
    const offeredNames = (capturedReq?.tools ?? []).map((t) => t.name);
    expect(offeredNames).toContain("calc_expression");
    expect(offeredNames).not.toContain("analyze_whole_document");
  });
});
