// The skills that ship with the harness, as Markdown text read by the same parser an app uses.
import type { Skill } from "../types.js";
import { parseSkill } from "./parse.js";

/** A number from a table: the form picks the operation, the column, the values to keep and a column
 *  to group by, and the harness calls aggregate_table with them. */
export const TABLE_NUMBER_SKILL = `---
name: table-number
description: A number from a table: a total, count, average, largest or smallest value
applies-to: table
steps:
  - ask: { operation: [sum, count, average, min, max, none], column: table-columns, filters: table-values, group: table-groups }
  - tool: aggregate_table
---
Give the number and say what was counted or added up. Use only numbers from the result.
`;

/** A value and everything in it, frozen: the built-in skills are shared by every question. */
function frozen<T>(value: T): T {
  if (value && typeof value === "object" && !Object.isFrozen(value)) {
    for (const inner of Object.values(value)) frozen(inner);
    Object.freeze(value);
  }
  return value;
}

/** The built-in skills, in the order they are tried. */
export const BUILTIN_SKILLS: readonly Skill[] = frozen([parseSkill(TABLE_NUMBER_SKILL)]);
