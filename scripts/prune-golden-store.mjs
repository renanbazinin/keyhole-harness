// Deletes the texts in test/golden/store that no golden file refers to any more, and any other file
// there (a text left half written). Run it with: npm run golden:prune, after `npx vitest run -u`
// (npm run golden:update does both). The format: test/helpers/golden.ts.
import { existsSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const golden = resolve(dirname(fileURLToPath(import.meta.url)), "..", "test", "golden");
const store = join(golden, "store");

// $id outside quoted strings, as storeRefs in test/helpers/golden-store.ts reads it.
const referred = new Set();
for (const name of readdirSync(golden).filter((item) => item.endsWith(".txt"))) {
  for (const match of readFileSync(join(golden, name), "utf8").matchAll(/"(?:[^"\\\n]|\\.)*"|\$([0-9a-f]{8})/g)) {
    if (match[1]) referred.add(match[1]);
  }
}

let kept = 0;
const deleted = [];
for (const name of existsSync(store) ? readdirSync(store) : []) {
  const id = /^([0-9a-f]{8})\.txt$/.exec(name)?.[1];
  if (id !== undefined && referred.has(id)) {
    kept++;
  } else {
    rmSync(join(store, name));
    deleted.push(name);
  }
}
for (const name of deleted) console.log(`deleted test/golden/store/${name}`);
console.log(`golden:prune: ${deleted.length} file(s) deleted, ${kept} text(s) kept.`);
