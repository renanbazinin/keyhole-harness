// The golden files and the store of the prompt text they refer to (see golden.ts for the format and
// the update flow). test/golden/store/<id>.txt holds one text and a final newline; id is the hash of
// the text.
//
// Test files run in parallel workers, and many golden files refer to the same text. A text is only
// ever written to a file of its own first, then renamed onto its name in one step: no worker reads a
// half-written text, and two workers that write one text write the same bytes.
import { expect, inject } from "vitest";
import { hash, renderFile, type Line } from "./golden.js";

/** The Node file functions the store uses. The tests have no Node types (tsconfig.json), so they are
 *  typed here; fs takes file URLs as paths. */
type Files = {
  readFileSync(path: URL, encoding: "utf8"): string;
  writeFileSync(path: URL, text: string): void;
  renameSync(from: URL, to: URL): void;
  unlinkSync(path: URL): void;
  mkdirSync(path: URL, options: { recursive: true }): void;
  readdirSync(path: URL): string[];
  existsSync(path: URL): boolean;
};
const node = (globalThis as { process?: { getBuiltinModule?(id: string): unknown } }).process;
if (!node?.getBuiltinModule) throw new Error("The golden store needs Node 22.3 or later (process.getBuiltinModule).");
export const files = node.getBuiltinModule("node:fs") as Files;

export const GOLDEN = new URL("../golden/", import.meta.url);
export const STORE = new URL("store/", GOLDEN);

/** The name of a file in the store: the id of its text, then .txt. */
export const ENTRY_NAME = /^([0-9a-f]{8})\.txt$/;

/**
 * The ids a golden file refers to as $id. A quoted string is skipped whole, so a $ inside one is
 * text, not a reference. scripts/prune-golden-store.mjs reads the files with the same pattern.
 */
export function storeRefs(golden: string): Set<string> {
  const ids = new Set<string>();
  for (const match of golden.matchAll(/"(?:[^"\\\n]|\\.)*"|\$([0-9a-f]{8})/g)) if (match[1]) ids.add(match[1]);
  return ids;
}

/** The whole file of the text with this id, or undefined when there is none. */
export function readEntry(id: string): string | undefined {
  try {
    return files.readFileSync(new URL(`${id}.txt`, STORE), "utf8");
  } catch (error) {
    if ((error as { code?: unknown }).code === "ENOENT") return undefined;
    throw error;
  }
}

function writeEntry(id: string, text: string): void {
  files.mkdirSync(STORE, { recursive: true });
  const temporary = new URL(`${id}.${crypto.randomUUID()}.tmp`, STORE);
  files.writeFileSync(temporary, `${text}\n`);
  try {
    files.renameSync(temporary, new URL(`${id}.txt`, STORE));
  } catch (error) {
    // Windows can refuse to replace a file that another worker has open: one that wrote the same text.
    files.unlinkSync(temporary);
    if (readEntry(id) !== `${text}\n`) throw error;
  }
}

/**
 * Checks the store against the texts a golden file refers to. With -u it writes each text that is
 * missing or differs; without, such a text fails the test. A file that holds another text with the
 * same hash always fails: the id cannot name both.
 */
function matchStore(name: string, texts: ReadonlyMap<string, string>): void {
  const update = inject("updateSnapshots");
  const problems: string[] = [];
  for (const [id, text] of texts) {
    const found = readEntry(id);
    if (found === `${text}\n`) continue;
    const foundText = found?.endsWith("\n") ? found.slice(0, -1) : found;
    if (foundText !== undefined && foundText !== text && hash(foundText) === id) {
      problems.push(`$${id} holds another text with the same hash: make hash() in golden.ts longer.`);
    } else if (update) {
      writeEntry(id, text);
    } else {
      const start = text.length > 60 ? `${JSON.stringify(text.slice(0, 60))}…` : JSON.stringify(text);
      problems.push(`$${id} ${found === undefined ? "is missing" : "differs from the text it stands for"}: ${start}`);
    }
  }
  if (problems.length > 0) {
    expect.fail(
      `${name}.txt refers to ${problems.length} text(s) that test/golden/store does not hold as they are now. ` +
        `Run \`npx vitest run -u\` to write them.\n  ${problems.join("\n  ")}`,
    );
  }
}

/**
 * Compares the record with test/golden/<name>.txt, byte for byte, and the prompt texts it refers to
 * with the store.
 */
export async function expectGolden(name: string, lines: readonly (Line | string)[]): Promise<void> {
  const { text, store } = renderFile(name, lines);
  // The path is taken from the test file, which is in test/.
  await expect(text).toMatchFileSnapshot(`./golden/${name}.txt`);
  matchStore(name, store);
}
