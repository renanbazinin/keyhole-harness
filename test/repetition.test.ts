// From the Studio's test/run.test.ts: the cases for detectRepetition and trimRepeatedTail, which
// moved to the harness (src/core/repetition.ts) in step 1.
import { describe, expect, it } from "vitest";
import { detectRepetition, trimRepeatedTail } from "../src/index.js";

describe("detectRepetition / trimRepeatedTail", () => {
  it("fires on degenerate loops", () => {
    expect(detectRepetition(`Intro.\n${"The answer is 42 because of the data. ".repeat(8)}`)).toBe(true);
    expect(detectRepetition("I am not sure. ".repeat(12))).toBe(true);
    expect(detectRepetition("لا أعرف. ".repeat(20))).toBe(true);
    expect(detectRepetition("ha".repeat(250))).toBe(true);
    const lineLoop = `${Array.from(
      { length: 40 },
      (_, i) => `${" ".repeat(i % 3)}Retrying the request now.${" ".repeat(i % 5)}`,
    ).join("\n")}\n`;
    expect(detectRepetition(lineLoop)).toBe(true);
  });

  it("does not fire on legitimate structure", () => {
    const table = [
      "| Line | Level | Message |",
      "|------|-------|---------|",
      ...Array.from({ length: 40 }, (_, i) => `| ${100 + i * 7} | ERROR | Connection to db-${i % 4} refused after ${i + 1} retries |`),
    ].join("\n");
    const list = Array.from(
      { length: 30 },
      (_, i) => `${i + 1}. Check the configuration of service ${String.fromCharCode(65 + (i % 26))}.`,
    ).join("\n");
    const code = `\`\`\`ts\n${Array.from({ length: 30 }, (_, i) => `const value${i} = compute(${i});`).join("\n")}\n\`\`\`\nThat is all.`;
    const sections = Array.from(
      { length: 8 },
      (_, i) => `Section ${i + 1}: details about item ${i + 1}.\n${"-".repeat(80)}`,
    ).join("\n");
    const prose = Array.from({ length: 20 }, (_, i) => `Step ${i + 1}: inspect component ${i * 3 + 1} and note its state.`).join(" ");
    // Six equal lines in a short answer: the line rule looks only at texts of 800 characters or more.
    const zeros = `The 6 by 6 zero matrix has a zero in every place:\n${"0 0 0 0 0 0\n".repeat(6)}`;
    // The last 800 characters hold 3 distinct lines: the line rule allows at most 2. (Inside an open
    // code block, where the rule for repeated chunks does not apply.)
    const requests = ["GET /health 200 3ms", "GET /metrics 200 5ms", "POST /login 401 12ms"];
    const threeLines = `The access log:\n\`\`\`\n${Array.from({ length: 60 }, (_, i) => requests[i % 3]).join("\n")}\n`;
    expect(zeros.length).toBeLessThan(800);
    expect(threeLines.length).toBeGreaterThan(800);
    expect(new Set(threeLines.slice(-800).split("\n").slice(1, -1))).toEqual(new Set(requests));
    for (const text of [
      table,
      list,
      code,
      sections,
      prose,
      zeros,
      `${zeros}Every one of its 36 entries is zero.`,
      threeLines,
      "I am not sure. ".repeat(11), // one copy short
      "ha".repeat(150), // a short unit needs a 400-character run
      `Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor. ${"no ".repeat(30)}`,
      `Initial weights: [${"0, ".repeat(100)}`,
      `\`\`\`json\n[${"0, ".repeat(300)}`, // inside an open code block
      `Here is the grid:\n\`\`\`python\ngrid = [\n${"    [0, 0, 0, 0],\n".repeat(12)}`,
      "",
    ]) {
      expect(detectRepetition(text), text.slice(0, 60)).toBe(false);
      expect(trimRepeatedTail(text), text.slice(0, 60)).toBe(text);
    }
  });

  it("trims a loop down to its first copy", () => {
    expect(trimRepeatedTail(`Intro.\n${"The answer is 42 because of the data. ".repeat(8)}`)).toBe(
      "Intro.\nThe answer is 42 because of the data.",
    );
    // The run starts inside the intro ("…of the data. " ends like the unit): cut at the sentence end.
    expect(trimRepeatedTail(`See the data. ${"The answer is 42 because of the data. ".repeat(8)}`)).toBe(
      "See the data. The answer is 42 because of the data.",
    );
    const body = Array.from(
      { length: 40 },
      (_, i) => `${i % 2 === 0 ? "- Check the logs." : "- Restart the server."}${" ".repeat(i % 5)}`,
    ).join("\n");
    expect(trimRepeatedTail(`Summary:\n${body}\n`)).toBe("Summary:\n- Check the logs.\n- Restart the server.");
    expect(trimRepeatedTail("No loop here.")).toBe("No loop here.");
  });

  // The Studio's case also times its tool-call stripping; that function stays in the Studio.
  it("stays linear on long blank runs and long texts (runs on every streaming flush)", () => {
    const blank = " ".repeat(200_000);
    const started = performance.now();
    const openJson = `Config:\n\`\`\`json\n${blank}x`;
    expect(detectRepetition(openJson)).toBe(false);
    const prose = Array.from({ length: 4000 }, (_, i) => `Sentence ${i} talks about item ${i * 7}.`).join(" ");
    expect(detectRepetition(prose)).toBe(false);
    // Quadratic behaviour would take many seconds on these inputs.
    expect(performance.now() - started).toBeLessThan(1500);
  });
});
