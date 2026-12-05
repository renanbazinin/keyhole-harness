import { describe, expect, it } from "vitest";
import pkg from "../package.json" with { type: "json" };

// Every entry point that package.json exports has a source file that loads in Node, with no
// browser global needed at import time.
describe("entry points", () => {
  const entries = Object.entries(pkg.exports).filter(([subpath]) => subpath !== "./package.json");

  it.each(entries)("%s loads from source", async (_subpath, target) => {
    const source = (target as { default: string }).default.replace("./dist/", "../src/").replace(/\.js$/, ".ts");
    await expect(import(source)).resolves.toBeTypeOf("object");
  });
});
