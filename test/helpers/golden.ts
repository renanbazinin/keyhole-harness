// The text form of the golden files under test/golden.
//
// One recorded entry per line: some words, then values in a JSON-like form that keeps what JSON
// loses. Keys stay in their own order, `undefined` is written out, and a marker such as <result>
// stands for an object that the test checks by identity instead of writing it again. A long string
// or a large value that occurs more than once in a file is written once, in the table at the top,
// and referred to as @id. The id is a hash of the text, so it does not move when other lines change.
//
// Prompt text, the text the harness writes for the model, is kept out of the files, so that new
// wording does not rewrite them all. Each text is stored once for all golden files, in
// test/golden/store/<id>.txt (the text and a final newline), and a file refers to it as $id, where
// id is the hash of the text. Prompt text is:
// - a string of 60 characters or more that is the `system` or `prompt` of a request, the `text` of a
//   part of a user message, or a value of a plan's `cards` (file cards and files sent whole);
// - every `description` in a tool declaration, however short;
// - a string of 60 characters or more that a test marks as `new Prompt(text)`.
// Where the same string occurs anywhere else in the file, it is referred to as $id too. A text that a
// plain text file cannot hold exactly (a carriage return, half of a surrogate pair) stays in the file.
// test/helpers/golden-store.ts compares and writes the store.
//
// To update the golden files, run `npm run golden:update`: that is `npx vitest run -u`, which
// rewrites the files and writes the texts they refer to, then `npm run golden:prune`, which deletes
// the texts no file refers to any more. (The u key of watch mode does not write the store.) A run
// without -u never writes the store: a test fails when a text it refers to is missing or differs
// from its file, and test/golden-store.test.ts fails when a file refers to a missing text, a text is
// not referred to, or a file name is not its text's hash.

const LONG_STRING = 60;
const LARGE_VALUE = 100;

/** Written as it is, without quotes: a marker for something that is not written out. */
export class Mark {
  constructor(readonly text: string) {}
}

/** A string that is prompt text wherever it stands: it is stored, not written (see the header). */
export class Prompt {
  constructor(readonly text: string) {}
}

/** Whether a plain text file holds the text exactly: no carriage return, no half of a surrogate pair. */
const storable = (text: string): boolean =>
  !/\r|[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/.test(text);

export type Line = { text: string; values: unknown[] };

/** FNV-1a over the UTF-16 units, as eight hex digits. */
export function hash(text: string): string {
  let value = 0x811c9dc5;
  for (let at = 0; at < text.length; at++) value = Math.imul(value ^ text.charCodeAt(at), 0x01000193);
  return (value >>> 0).toString(16).padStart(8, "0");
}

/**
 * A deep copy of the value as it is now, to be written later. `cut` names objects to replace by a
 * marker; each text in `scrub` (wording of the JavaScript engine) is replaced inside strings.
 */
export function capture(
  value: unknown,
  options: { cut?: Map<object, string>; scrub?: readonly string[] } = {},
  path: readonly object[] = [],
): unknown {
  if (typeof value === "string") {
    let text = value;
    for (const wording of options.scrub ?? []) text = text.split(wording).join("<engine text>");
    return text;
  }
  if (typeof value === "function") return new Mark("<function>");
  // Prompt text is a string too: the same wording is scrubbed from it.
  if (value instanceof Prompt) return new Prompt(capture(value.text, options) as string);
  if (value === null || typeof value !== "object" || value instanceof Mark) return value;
  const marker = options.cut?.get(value);
  if (marker !== undefined) return new Mark(marker);
  if (path.includes(value)) return new Mark("<circular>");
  const inside = [...path, value];
  if (Array.isArray(value)) return Array.from(value, (item) => capture(item, options, inside));
  if (value instanceof Set) return new Mark(`Set${plain(capture([...value], options, inside))}`);
  const proto: unknown = Object.getPrototypeOf(value);
  if (proto !== Object.prototype && proto !== null) return new Mark(`<${value.constructor.name}>`);
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, capture(item, options, inside)]));
}

const quote = (text: string): string =>
  JSON.stringify(text).replace(/[\u007f-\uffff]/g, (unit) => `\\u${unit.charCodeAt(0).toString(16).padStart(4, "0")}`);

const keyText = (key: string): string => (/^[A-Za-z_$][\w$]*$/.test(key) ? key : quote(key));

const texts = new WeakMap<object, string>();

/** The whole text of a captured value, with nothing referred to the table. */
export function plain(node: unknown): string {
  if (node === undefined) return "undefined";
  if (typeof node === "string") return quote(node);
  if (typeof node === "number") return Object.is(node, -0) ? "-0" : String(node);
  if (node === null || typeof node !== "object") return String(node);
  if (node instanceof Mark) return node.text;
  if (node instanceof Prompt) return quote(node.text);
  let text = texts.get(node);
  if (text === undefined) {
    text = Array.isArray(node)
      ? `[${node.map((item) => plain(item)).join(",")}]`
      : `{${Object.entries(node).map(([key, item]) => `${keyText(key)}:${plain(item)}`).join(",")}}`;
    texts.set(node, text);
  }
  return text;
}

const isContainer = (node: unknown): node is object =>
  node !== null && typeof node === "object" && !(node instanceof Mark) && !(node instanceof Prompt);

const children = (node: object): unknown[] => (Array.isArray(node) ? node : Object.values(node));

/** The string a node holds: the node itself, or the text of a Prompt. */
const stringOf = (node: unknown): string | undefined =>
  typeof node === "string" ? node : node instanceof Prompt ? node.text : undefined;

/** The prompt text among the values of the lines (see the header). */
function findPrompts(lines: readonly (Line | string)[]): Set<string> {
  const found = new Set<string>();
  const add = (text: string, long = true): void => {
    if ((long ? text.length >= LONG_STRING : text.length > 0) && storable(text)) found.add(text);
  };
  // `key` is the key the node stands under (an array passes its own to its items); `outer` is the
  // key of the object that holds the node.
  const find = (node: unknown, key?: string, outer?: string): void => {
    if (node instanceof Prompt) return add(node.text);
    if (typeof node === "string") {
      if (key === "description") add(node, false);
      else if (key === "system" || key === "prompt" || outer === "cards") add(node);
      return;
    }
    if (!isContainer(node)) return;
    if (Array.isArray(node)) return node.forEach((item) => find(item, key, outer));
    const { role, parts } = node as { role?: unknown; parts?: unknown };
    if (role === "user" && Array.isArray(parts)) {
      for (const part of parts) {
        const text: unknown = isContainer(part) ? (part as { text?: unknown }).text : undefined;
        if (typeof text === "string") add(text);
      }
    }
    for (const [name, item] of Object.entries(node)) find(item, name, key);
  };
  for (const line of lines) if (typeof line !== "string") line.values.forEach((value) => find(value));
  return found;
}

/**
 * The text of a golden file (a heading, the table of repeated values, then the lines), and the
 * prompt texts it refers to as $id, by id.
 */
export function renderFile(title: string, lines: readonly (Line | string)[]): { text: string; store: Map<string, string> } {
  const prompts = findPrompts(lines);

  // First pass: count long strings and large values. A value seen before is not looked into again,
  // so its parts are counted once. Prompt text is stored, not counted.
  const counts = new Map<string, number>();
  const count = (node: unknown): void => {
    const string = stringOf(node);
    if (string !== undefined) {
      if (string.length >= LONG_STRING && !prompts.has(string)) counts.set(plain(string), (counts.get(plain(string)) ?? 0) + 1);
      return;
    }
    if (!isContainer(node)) return;
    const text = plain(node);
    if (text.length >= LARGE_VALUE) {
      const seen = counts.get(text) ?? 0;
      counts.set(text, seen + 1);
      if (seen > 0) return;
    }
    children(node).forEach(count);
  };
  // The value of a line itself always stays on its line: only its parts go to the table.
  for (const line of lines) {
    if (typeof line === "string") continue;
    for (const value of line.values) {
      if (isContainer(value)) children(value).forEach(count);
      else count(value);
    }
  }

  // Second pass: write, sending every repeated one to the table.
  const ids = new Map<string, string>();
  const taken = new Set<string>();
  const table: string[] = [];
  const refer = (text: string, write: () => string): string => {
    let id = ids.get(text);
    if (id === undefined) {
      id = `@${hash(text)}`;
      while (taken.has(id)) id += "x";
      taken.add(id);
      ids.set(text, id);
      const slot = table.push("") - 1;
      table[slot] = `${id} = ${write()}`;
    }
    return id;
  };
  const store = new Map<string, string>();
  const stored = (text: string): string => {
    const id = hash(text);
    const known = store.get(id);
    if (known === undefined) store.set(id, text);
    else if (known !== text) throw new Error(`Two prompt texts of ${title} have the id ${id}: make hash() longer.`);
    return `$${id}`;
  };
  const write = (node: unknown): string => {
    const string = stringOf(node);
    if (string !== undefined) {
      if (prompts.has(string)) return stored(string);
      const text = plain(string);
      return string.length >= LONG_STRING && (counts.get(text) ?? 0) > 1 ? refer(text, () => text) : text;
    }
    if (!isContainer(node)) return plain(node);
    const text = plain(node);
    if (text.length >= LARGE_VALUE && (counts.get(text) ?? 0) > 1) return refer(text, () => inner(node));
    return inner(node);
  };
  const inner = (node: object): string =>
    Array.isArray(node)
      ? `[${node.map((item) => write(item)).join(",")}]`
      : `{${Object.entries(node).map(([key, item]) => `${keyText(key)}:${write(item)}`).join(",")}}`;

  const body = lines.map((line) =>
    typeof line === "string"
      ? line
      : [line.text, ...line.values.map((value) => (isContainer(value) ? inner(value) : write(value)))].join(" "),
  );
  const text = [
    `# ${title}`,
    "# Format: test/helpers/golden.ts. @id is an entry of the table; $id is test/golden/store/<id>.txt; <...> is a marker.",
    "",
    "## table",
    ...table,
    "",
    ...body,
    "",
  ].join("\n");
  return { text, store };
}
