// From the Studio's test/harness-eval.test.ts (tiny-harness-studio at 12757f9): the cases that test only the harness.
import { describe, expect, it } from "vitest";
import { createJsSandboxTool } from "../src/sandbox/index.js";

describe("harness-eval end-to-end scenarios", () => {
  it("handles JS sandbox tool cleanly in Node when Web Worker is unavailable", async () => {
    const sandboxTool = createJsSandboxTool();
    const res = await sandboxTool.execute({ code: "return 2 + 2;" }, {});
    expect(res.ok).toBe(false);
    expect(String(res.error)).toContain("Web Worker JS sandbox is unavailable");
  });
});
