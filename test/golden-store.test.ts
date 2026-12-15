// The store of prompt text that the golden files refer to (test/helpers/golden.ts): every text a
// file refers to is in test/golden/store, every text there is referred to, and the name of each is
// the hash of its text. The golden tests check the texts of their own file; this checks all of them,
// whichever tests run.
//
// A run with -u rewrites the golden files and the store while this test would read them, so it is
// skipped then. After -u, `npm run golden:prune` deletes the texts no file refers to any more
// (`npm run golden:update` does both).
import { expect, inject, test } from "vitest";
import { capture, hash, Prompt, renderFile } from "./helpers/golden.js";
import { ENTRY_NAME, files, GOLDEN, readEntry, STORE, storeRefs } from "./helpers/golden-store.js";

test("prompt text goes to the store, everything else stays in the file", () => {
  const long = (word: string): string => `${word} `.repeat(15).trim();
  const system = long("system");
  const card = long("card");
  const planned = long("planned");
  const note = long("note");
  const question = long("question");
  const answer = long("answer");
  const marked = long("marked");
  const request = {
    system,
    messages: [
      { role: "user", parts: [{ text: card }, { text: "Short question?" }] },
      { role: "assistant", parts: [{ text: answer }] },
      { role: "tools", calls: [], answers: [{ call: { name: "read" }, result: { text: card, content: question } }] },
      { role: "user", parts: [{ text: note }] },
    ],
    tools: [{ name: "read", description: "Reads.", parameters: { type: "object", properties: { n: { type: "integer", description: "A line." } } } }],
  };
  const { text, store } = renderFile("t", [
    { text: "send", values: [request] },
    { text: "generateText", values: [{ system: "Short system.", prompt: question }] },
    // `planned` is only in the plan's cards: it is stored for that alone.
    { text: "plan", values: [{ cards: { log: card, csv: planned }, decisions: [] }] },
    { text: "marked", values: [new Prompt(marked), new Prompt("Short mark."), new Prompt(`${marked}\r\n`)] },
  ]);
  // In the store: the system text, user message parts, a generateText prompt, cards, every
  // description, marked texts; and the same strings wherever else they occur (the tool result's card).
  const stored = [system, card, planned, note, question, "Reads.", "A line.", marked];
  expect([...store.values()].sort()).toEqual(stored.sort());
  for (const item of stored) expect(text).toContain(`$${hash(item)}`);
  expect(text.split(`$${hash(card)}`).length - 1, "the card: a user part, the tool result, the plan").toBe(3);
  // In the file: short texts, assistant parts, texts a plain text file cannot hold.
  for (const kept of ["Short question?", answer, "Short system.", "Short mark.", `${marked}\\r\\n`]) expect(text).toContain(kept);
  expect([...storeRefs(text)].sort()).toEqual([...store.keys()].sort());
  // A $ inside a quoted string is text, not a reference.
  expect([...storeRefs(`x {a:"cost $00c0ffee",b:$12345678,c:"\\"$0badf00d"}`)]).toEqual(["12345678"]);
  // Wording of the engine is scrubbed from marked text as from any string, so it never reaches the store.
  expect(capture({ guide: new Prompt("Run it: engine words here.") }, { scrub: ["engine words"] })).toStrictEqual({
    guide: new Prompt("Run it: <engine text> here."),
  });
});

test.skipIf(inject("updateSnapshots"))("the golden files and the store of their prompt text agree", () => {
  const referred = new Map<string, string[]>();
  const goldens = files.readdirSync(GOLDEN).filter((name) => name.endsWith(".txt"));
  for (const name of goldens) {
    for (const id of storeRefs(files.readFileSync(new URL(name, GOLDEN), "utf8"))) {
      referred.set(id, [...(referred.get(id) ?? []), name]);
    }
  }
  const stored = files.existsSync(STORE) ? files.readdirSync(STORE) : [];
  const ids = new Set(stored.flatMap((name) => ENTRY_NAME.exec(name)?.[1] ?? []));

  const missing = [...referred].filter(([id]) => !ids.has(id)).map(([id, names]) => `$${id} (${names.join(", ")})`);
  const misnamed = [...ids].filter((id) => {
    const file = readEntry(id) ?? "";
    return !file.endsWith("\n") || hash(file.slice(0, -1)) !== id;
  });
  const unreferenced = [...ids].filter((id) => !referred.has(id));
  const strays = stored.filter((name) => !ENTRY_NAME.test(name));

  expect(goldens.length).toBeGreaterThan(0);
  expect.soft(missing, "texts a golden file refers to that are not in test/golden/store: run `npx vitest run -u`").toEqual([]);
  expect.soft(misnamed, "texts whose file name is not the hash of the text (a file is the text and a newline)").toEqual([]);
  expect.soft(unreferenced, "texts no golden file refers to: run `npm run golden:prune`").toEqual([]);
  expect.soft(strays, "files in test/golden/store that are not texts: run `npm run golden:prune`").toEqual([]);
});
