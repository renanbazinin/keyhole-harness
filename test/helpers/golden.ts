// The text form of the golden files under test/golden.
//
// One recorded entry per line: some words, then values in a JSON-like form that keeps what JSON
// loses. Keys stay in their own order, `undefined` is written out, and a marker such as <result>
// stands for an object that the test checks by identity instead of writing it again. A long string
// or a large value that occurs more than once in a file is written once, in the table at the top,
// and referred to as @id. The id is a hash of the text, so it does not move when other lines change.

const LONG_STRING = 60;
const LARGE_VALUE = 100;

/** Written as it is, without quotes: a marker for something that is not written out. */
export class Mark {
  constructor(readonly text: string) {}
}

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
  node !== null && typeof node === "object" && !(node instanceof Mark);

const children = (node: object): unknown[] => (Array.isArray(node) ? node : Object.values(node));

/** The text of a golden file: a heading, the table of repeated values, then the lines. */
export function renderFile(title: string, lines: readonly (Line | string)[]): string {
  // First pass: count long strings and large values. A value seen before is not looked into again,
  // so its parts are counted once.
  const counts = new Map<string, number>();
  const count = (node: unknown): void => {
    if (typeof node === "string") {
      if (node.length >= LONG_STRING) counts.set(plain(node), (counts.get(plain(node)) ?? 0) + 1);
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
  const write = (node: unknown): string => {
    if (typeof node === "string") {
      const text = plain(node);
      return node.length >= LONG_STRING && (counts.get(text) ?? 0) > 1 ? refer(text, () => text) : text;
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
  return [
    `# ${title}`,
    "# Format: test/helpers/golden.ts. @id is an entry of the table; <...> is a marker.",
    "",
    "## table",
    ...table,
    "",
    ...body,
    "",
  ].join("\n");
}
