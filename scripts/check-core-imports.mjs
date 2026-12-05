// Fails when a file reachable from the core entry (src/index.ts) imports a Node built-in.
// The core must run in a browser. Run it with: npm run check:core
import { existsSync, readFileSync } from "node:fs";
import { builtinModules } from "node:module";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const entry = join(root, "src", "index.ts");
const builtins = new Set(builtinModules);

/** The source file a relative import names: "./a.js" is "./a.ts" in src. */
function sourceOf(from, specifier) {
  const base = resolve(dirname(from), specifier);
  return [base.replace(/\.js$/, ".ts"), `${base}.ts`, join(base, "index.ts")].find((file) => existsSync(file));
}

const seen = new Set();
const queue = [entry];
const problems = [];
while (queue.length > 0) {
  const file = queue.pop();
  if (seen.has(file)) continue;
  seen.add(file);
  // The TypeScript scanner lists imports, re-exports, import() and require(). Words in comments
  // and strings do not count.
  const { importedFiles } = ts.preProcessFile(readFileSync(file, "utf8"), true, true);
  for (const { fileName: specifier } of importedFiles) {
    if (specifier.startsWith("node:") || builtins.has(specifier)) {
      problems.push(`${relative(root, file)} imports "${specifier}"`);
    } else if (specifier.startsWith(".")) {
      const next = sourceOf(file, specifier);
      if (next) queue.push(next);
      else problems.push(`${relative(root, file)} imports "${specifier}", which was not found`);
    }
  }
}

if (problems.length > 0) {
  console.error(`The core entry reaches a Node built-in:\n  ${problems.join("\n  ")}`);
  process.exit(1);
}
console.log(`check:core: ${seen.size} file(s) reachable from src/index.ts, no Node built-in imported.`);
