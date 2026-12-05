// Checks the core. Run it with: npm run check:core
// - No file reachable from the root entry (src/index.ts) or the web entry (src/web/index.ts) imports a
//   Node built-in: the package must run in a browser.
// - Every file under src/core (the loop and its types) imports only files under src/core: no
//   package, no node: import, nothing of src/files.
// - No file under src/core contains the word "document", in any letter case, in code, strings or
//   comments: the core has no file code.
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { builtinModules } from "node:module";
import { dirname, isAbsolute, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const entries = [join(root, "src", "index.ts"), join(root, "src", "web", "index.ts")];
const core = join(root, "src", "core");
const builtins = new Set(builtinModules);
const isBuiltin = (specifier) => specifier.startsWith("node:") || builtins.has(specifier);

/** The source file a relative import names: "./a.js" is "./a.ts" in src. */
function sourceOf(from, specifier) {
  const base = resolve(dirname(from), specifier);
  return [base.replace(/\.js$/, ".ts"), `${base}.ts`, join(base, "index.ts")].find((file) => existsSync(file));
}

// The TypeScript scanner lists imports, re-exports, import() and require(). Words in comments
// and strings do not count.
const importsOf = (file) => ts.preProcessFile(readFileSync(file, "utf8"), true, true).importedFiles.map((f) => f.fileName);

const seen = new Set();
const queue = [...entries];
const reached = [];
while (queue.length > 0) {
  const file = queue.pop();
  if (seen.has(file)) continue;
  seen.add(file);
  for (const specifier of importsOf(file)) {
    if (isBuiltin(specifier)) {
      reached.push(`${relative(root, file)} imports "${specifier}"`);
    } else if (specifier.startsWith(".")) {
      const next = sourceOf(file, specifier);
      if (next) queue.push(next);
      else reached.push(`${relative(root, file)} imports "${specifier}", which was not found`);
    }
  }
}

const coreFiles = readdirSync(core, { recursive: true, withFileTypes: true })
  .filter((item) => item.isFile())
  .map((item) => join(item.parentPath, item.name));
const outside = [];
const words = [];
for (const file of coreFiles) {
  const name = relative(root, file);
  for (const specifier of importsOf(file)) {
    if (isBuiltin(specifier)) {
      outside.push(`${name} imports the Node built-in "${specifier}"`);
    } else if (!specifier.startsWith(".")) {
      outside.push(`${name} imports the package "${specifier}"`);
    } else {
      const target = relative(core, resolve(dirname(file), specifier));
      if (target.startsWith("..") || isAbsolute(target)) outside.push(`${name} imports "${specifier}", outside src/core`);
    }
  }
  readFileSync(file, "utf8")
    .split("\n")
    .forEach((line, at) => {
      if (/document/i.test(line)) words.push(`${name}:${at + 1}: ${line.trim()}`);
    });
}

const problems = [
  ...(reached.length > 0 ? [`A browser entry reaches a Node built-in:\n  ${reached.join("\n  ")}`] : []),
  ...(outside.length > 0 ? [`A file in src/core imports something outside src/core:\n  ${outside.join("\n  ")}`] : []),
  ...(words.length > 0 ? [`A file in src/core has the word "document":\n  ${words.join("\n  ")}`] : []),
];
if (problems.length > 0) {
  console.error(problems.join("\n"));
  process.exit(1);
}
console.log(
  `check:core: ${seen.size} file(s) reachable from src/index.ts and src/web/index.ts, no Node built-in imported; ` +
    `${coreFiles.length} file(s) in src/core, which import only src/core and have no "document" word.`,
);
