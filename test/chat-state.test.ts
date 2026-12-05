// From the Studio's test/chat-state.test.ts (tiny-harness-studio at 12757f9): the cases that test only the harness.
import { describe, expect, it } from "vitest";
import { parseWebLlmProgressText, resolveLoadableModelId } from "../src/adapters/webllm.js";

describe("formatting & model helpers", () => {
  it("parses WebLLM progress text", () => {
    expect(
      parseWebLlmProgressText("Fetching param cache[12/38]: 512MB fetched. 34% completed, 21 secs elapsed."),
    ).toMatchObject({ phase: "download", doneMB: 512, shardIndex: 12, shardTotal: 38, label: "Downloading model · 512 MB" });
    expect(parseWebLlmProgressText("Loading model from cache[3/38]: 120MB loaded. 9% completed")).toMatchObject({
      phase: "load-cache",
      doneMB: 120,
    });
    expect(parseWebLlmProgressText("Loading GPU shader modules[10/76]: 13% completed").phase).toBe("init");
    expect(parseWebLlmProgressText(undefined).label).toBe("Preparing…");
  });

  it("falls back to f32 builds on GPUs without shader-f16", () => {
    expect(resolveLoadableModelId("gemma-2-2b-it-q4f16_1-MLC", { supported: true, hasShaderF16: false })).toBe(
      "gemma-2-2b-it-q4f32_1-MLC",
    );
    expect(resolveLoadableModelId("gemma-2-2b-it-q4f16_1-MLC", { supported: true, hasShaderF16: true })).toBe(
      "gemma-2-2b-it-q4f16_1-MLC",
    );
    expect(resolveLoadableModelId("gemma3-1b-it-q4f16_1-MLC", { supported: true, hasShaderF16: false })).toBe(
      "gemma3-1b-it-q4f16_1-MLC",
    );
  });
});
