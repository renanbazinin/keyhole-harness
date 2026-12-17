// Runs the skills that apply to a question's files, before the loop's first request. Each asks its
// form (askForm); the first whose answers make a call gives the loop that call, as turn 1, and its
// body for the system text.
import { askForm, formFits } from "../../core/forms.js";
import type { QuestionContext, ToolCall } from "../../core/types.js";
import type { HarnessEvent, Skill, SkillRun, StoredDocument } from "../types.js";
import { formTables, tableForm } from "./table.js";

export type SkillsOutcome = {
  /** What each skill asked for got, in order. */
  runs: SkillRun[];
  /** The call of the skill that ran. */
  call?: ToolCall;
  /** That skill's body. */
  body?: string;
};

/**
 * Asks the forms of the skills that apply to `documents`, in order, until one runs. A skill whose
 * form does not fit the window is not asked: it is recorded as skipped, "too long", with no ask. Each
 * skill is emitted as a skill_run event. Throws only an abort, and errors of the files' own reading.
 */
export async function runSkills(
  question: QuestionContext,
  documents: readonly StoredDocument[],
  skills: readonly Skill[],
): Promise<SkillsOutcome> {
  const runs: SkillRun[] = [];
  const tables = formTables(documents);
  if (tables.length === 0) return { runs };
  const record = (run: SkillRun) => {
    runs.push(run);
    const event: HarnessEvent = { type: "skill_run", timestamp: Date.now(), ...run };
    question.emit(event);
  };
  for (const skill of skills) {
    if (skill.appliesTo !== "table") continue;
    const made = tableForm(skill, tables, question.userText, (form) => formFits(question, form));
    const result = made.form ? await askForm(question, made.form, made.check) : undefined;
    if (!result || result.asks === 0) {
      record({ skill: skill.name, picks: {}, asks: 0, outcome: "skipped", misses: [], reason: "too long" });
      continue;
    }
    const call = result.outcome === "filled" && result.picks ? made.call(result.picks) : undefined;
    record({
      skill: skill.name,
      picks: made.picks(result.answers),
      asks: result.asks === 1 ? 1 : 2,
      outcome: result.outcome === "skipped" ? "skipped" : call ? "ran" : "none",
      misses: result.misses.map(({ ask, field, value, reason, choices }) => ({ ask, field, value, reason, ...(choices ? { choices } : {}) })),
      ...(call ? { call } : {}),
      ...(result.reason ? { reason: result.reason } : {}),
      ...(result.error !== undefined ? { error: result.error } : {}),
    });
    if (call) return { runs, call, ...(skill.body ? { body: skill.body } : {}) };
  }
  return { runs };
}
