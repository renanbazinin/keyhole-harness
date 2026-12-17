// Skills: Markdown with a frontmatter of steps that the harness runs itself. parseSkill reads exactly
// the subset the built-in skills use, with no YAML library: `key: value` lines, a `steps:` list of
// `- ask: { field: [word, word], field: source }` and `- tool: name`, then the body. Anything else
// is an error that says what is wrong and on which line.
import type { Skill, SkillField, SkillSource, SkillStep } from "../types.js";

const SOURCES: readonly SkillSource[] = ["table-columns", "table-values", "table-groups"];
const TOOLS = ["aggregate_table"] as const;
const APPLIES_TO = ["table"] as const;
const KEYS = ["name", "description", "applies-to", "steps"] as const;
/** The words an aggregate_table skill's operation list may hold: "average" is aggregate_table's avg. */
export const SKILL_OPERATIONS = ["sum", "count", "average", "min", "max", "none"] as const;

const quotedList = (items: readonly string[]): string =>
  items.length <= 1
    ? items.map((item) => `"${item}"`).join("")
    : `${items.slice(0, -1).map((item) => `"${item}"`).join(", ")} and "${items.at(-1)}"`;

/** A scalar value without the quotes around it, if it has them. */
function scalar(value: string): string {
  const text = value.trim();
  const quote = text[0];
  return text.length >= 2 && (quote === '"' || quote === "'") && text.endsWith(quote) ? text.slice(1, -1) : text;
}

/** The entries of a flow mapping's inside, split at the commas outside brackets. */
function entries(inside: string, where: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let current = "";
  for (const character of inside) {
    if (character === "[") depth++;
    if (character === "]") depth--;
    if (depth < 0) throw new Error(`${where}: a "]" closes no "[".`);
    if (character === "," && depth === 0) {
      parts.push(current);
      current = "";
    } else {
      current += character;
    }
  }
  if (depth !== 0) throw new Error(`${where}: a "[" is not closed.`);
  parts.push(current);
  return parts.map((part) => part.trim());
}

const WORD = /^[\p{L}\p{N}][\p{L}\p{N}_-]*$/u;

/** The fields of `{ operation: [sum, count], column: table-columns }`. */
function askFields(value: string, where: string): SkillField[] {
  const text = value.trim();
  if (!text.startsWith("{") || !text.endsWith("}")) {
    throw new Error(`${where}: an ask step is a mapping on one line, as in "- ask: { operation: [sum, count], column: table-columns }".`);
  }
  const fields: SkillField[] = [];
  for (const entry of entries(text.slice(1, -1), where)) {
    if (!entry) throw new Error(`${where}: the ask has an empty entry.`);
    const match = /^([\p{L}\p{N}_-]+)\s*:\s*(.+)$/u.exec(entry);
    if (!match) throw new Error(`${where}: "${entry}" is not "field: [words]" or "field: source".`);
    const name = match[1]!;
    const given = match[2]!.trim();
    // A reply's line names a field with or without a final "s": two names that differ so would be one.
    const key = name.toLowerCase();
    const clash = fields.find((field) => {
      const other = field.name.toLowerCase();
      return other === key || other === `${key}s` || `${other}s` === key;
    });
    if (clash) {
      throw new Error(
        clash.name.toLowerCase() === key
          ? `${where}: the field "${name}" is there twice.`
          : `${where}: the fields "${clash.name}" and "${name}" differ only by a final "s", so a reply's lines could not tell them apart.`,
      );
    }
    if (key === "question") throw new Error(`${where}: a field is named "question", which the form uses for the question itself.`);
    if (given.startsWith("[")) {
      if (!given.endsWith("]")) throw new Error(`${where}: the list of "${name}" is not closed with "]".`);
      const choices = entries(given.slice(1, -1), where);
      const bad = choices.find((choice) => !WORD.test(choice));
      if (bad !== undefined) {
        throw new Error(`${where}: "${bad}" in the list of "${name}" is not a word (letters, digits, "-" and "_").`);
      }
      if (new Set(choices).size !== choices.length) throw new Error(`${where}: the list of "${name}" has a word twice.`);
      fields.push({ name, choices });
    } else if ((SOURCES as readonly string[]).includes(given)) {
      fields.push({ name, source: given as SkillSource });
    } else {
      throw new Error(`${where}: unknown source "${given}" for "${name}". The sources are ${quotedList(SOURCES)}, or a list of words in [ ].`);
    }
  }
  if (fields.length === 0) throw new Error(`${where}: the ask has no field.`);
  return fields;
}

/** Checks what aggregate_table needs of the ask before it: one list of operations, and at most one
 *  field of each source. */
function checkAggregateAsk(fields: readonly SkillField[], where: string): void {
  const lists = fields.filter((field): field is { name: string; choices: string[] } => "choices" in field);
  if (lists.length !== 1) {
    throw new Error(`${where}: aggregate_table needs an ask with one list of operations, and it has ${lists.length}.`);
  }
  const unknown = lists[0]!.choices.filter((choice) => !(SKILL_OPERATIONS as readonly string[]).includes(choice));
  if (unknown.length > 0) {
    throw new Error(`${where}: aggregate_table has no operation ${quotedList(unknown)}. Its operations are ${quotedList(SKILL_OPERATIONS)}.`);
  }
  if (!lists[0]!.choices.some((choice) => choice !== "none")) {
    throw new Error(`${where}: the list of "${lists[0]!.name}" has no operation but "none".`);
  }
  const needsColumn = lists[0]!.choices.filter((choice) => choice !== "count" && choice !== "none");
  if (needsColumn.length > 0 && !fields.some((field) => "source" in field && field.source === "table-columns")) {
    throw new Error(`${where}: ${quotedList(needsColumn)} ${needsColumn.length === 1 ? "needs" : "need"} a column: add a field of table-columns.`);
  }
  for (const source of SOURCES) {
    const named = fields.filter((field) => "source" in field && field.source === source);
    if (named.length > 1) throw new Error(`${where}: aggregate_table takes one field of ${source}, and the ask has ${named.length}.`);
  }
  if (fields.some((field) => field.name.toLowerCase() === "table")) {
    throw new Error(`${where}: a field is named "table", which the harness adds itself when the files have several tables.`);
  }
}

/**
 * Reads a skill: a frontmatter between two "---" lines, then the body.
 *
 *     ---
 *     name: table-number
 *     description: A number from a table
 *     applies-to: table
 *     steps:
 *       - ask: { operation: [sum, count, none], column: table-columns }
 *       - tool: aggregate_table
 *     ---
 *     Give the number.
 *
 * The keys are name (lowercase letters, digits and "-"), description, applies-to ("table") and steps:
 * one ask, then one tool (aggregate_table), whose ask has one list of operations (sum, count,
 * average, min, max and none) and at most one field of each source (table-columns, table-values,
 * table-groups). Throws an Error that names the line and what is wrong.
 */
export function parseSkill(text: string): Skill {
  const lines = text.replace(/^﻿/, "").split(/\r\n|\r|\n/);
  let open = 0;
  while (open < lines.length && !lines[open]!.trim()) open++;
  if (lines[open]?.trim() !== "---") throw new Error('A skill starts with a line "---", then its frontmatter, then "---" again.');
  let close = open + 1;
  while (close < lines.length && lines[close]!.trim() !== "---") close++;
  if (close >= lines.length) throw new Error(`The frontmatter opened on line ${open + 1} has no closing "---" line.`);

  const values = new Map<string, string>();
  const steps: SkillStep[] = [];
  let inSteps = false;
  for (let at = open + 1; at < close; at++) {
    const line = lines[at]!;
    const where = `Line ${at + 1}`;
    if (!line.trim()) continue;
    const step = /^\s*-\s+([^:\s]+)\s*:\s*(.*)$/.exec(line);
    if (step) {
      if (!inSteps) throw new Error(`${where}: a list item outside "steps:".`);
      const kind = step[1]!;
      const value = step[2]!;
      if (kind === "ask") {
        steps.push({ kind: "ask", fields: askFields(value, where) });
      } else if (kind === "tool") {
        const tool = value.trim();
        if (!(TOOLS as readonly string[]).includes(tool)) {
          throw new Error(`${where}: unknown tool "${tool}". The tools a skill can call are ${quotedList(TOOLS)}.`);
        }
        steps.push({ kind: "tool", tool: tool as (typeof TOOLS)[number] });
      } else {
        throw new Error(`${where}: unknown step "${kind}". A step is "ask" or "tool".`);
      }
      continue;
    }
    const pair = /^([A-Za-z][\w-]*)\s*:(.*)$/.exec(line);
    if (!pair) throw new Error(`${where}: "${line.trim()}" is not "key: value" or a step.`);
    const key = pair[1]!;
    const value = pair[2]!.trim();
    if (!(KEYS as readonly string[]).includes(key)) throw new Error(`${where}: unknown key "${key}". A skill's keys are ${quotedList(KEYS)}.`);
    if (values.has(key)) throw new Error(`${where}: the key "${key}" is there twice.`);
    values.set(key, value);
    inSteps = key === "steps";
    if (inSteps && value) throw new Error(`${where}: "steps:" takes its steps on the lines under it, each starting with "- ".`);
    if (!inSteps && !scalar(value)) throw new Error(`${where}: "${key}" has no value.`);
  }

  for (const key of KEYS) if (!values.has(key)) throw new Error(`The skill has no "${key}".`);
  const name = scalar(values.get("name")!);
  if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(name)) {
    throw new Error(`The skill's name "${name}" is not lowercase letters and digits joined by "-".`);
  }
  const appliesTo = scalar(values.get("applies-to")!);
  if (!(APPLIES_TO as readonly string[]).includes(appliesTo)) {
    throw new Error(`The skill applies to "${appliesTo}", which is not known. A skill applies to ${quotedList(APPLIES_TO)}.`);
  }
  const [ask, tool, ...more] = steps;
  if (ask?.kind !== "ask" || tool?.kind !== "tool" || more.length > 0) {
    throw new Error(`The skill has ${steps.length} ${steps.length === 1 ? "step" : "steps"}: a skill takes one ask step, then one tool step.`);
  }
  if (tool.tool === "aggregate_table") checkAggregateAsk(ask.fields, `The ask of "${name}"`);

  return {
    name,
    description: scalar(values.get("description")!),
    appliesTo: appliesTo as Skill["appliesTo"],
    steps,
    body: lines.slice(close + 1).join("\n").trim(),
  };
}
