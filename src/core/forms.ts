// Forms: a short request whose reply is a few "field: answer" lines, which code reads and checks.
// A plugin asks one before the loop's first request, to learn what to compute for the question. An
// answer the check refuses is asked for once more, with a note on each; a second miss, a reply with
// no form lines, or an error gives the form up, and the question goes on without it.
import { estimateMessageTokens, estimateSystemTokens, REPLY_TOKENS, requestTokensFor } from "./harness.js";
import { composed, foldCase, removeInvisible, sliceWhole } from "./text-utils.js";
import { extractThinkingAndText, stripThinkTags } from "./thinking.js";
import type { ChatMessage, ModelAdapter, ModelMessage, ModelReply, ModelTextMessage, QuestionContext } from "./types.js";

/** The system text of every form. */
export const FORM_SYSTEM = "You fill in forms. Reply with the form's lines only.";

/** What a form's reply may take when the adapter switches thinking off: a few short lines. */
const FORM_OUTPUT_TOKENS = 160;
/** With any other adapter the model may think first: up to 600 tokens, and an eighth of the window. */
const THINKING_FORM_OUTPUT_TOKENS = 600;
/** Room the first request leaves for a second ask's note. */
const NOTE_TOKENS = 200;
/** How much of an earlier question or answer a form quotes. */
const EARLIER_CHARACTERS = 300;
/** How much of the question a form quotes: its start and its end. */
const QUESTION_CHARACTERS = 1_200;
/** How much of a refused answer a note repeats. */
const ECHO_CHARACTERS = 80;

export type FormField = {
  /** The name a reply's line starts with, then a colon: "operation: sum". */
  name: string;
  /** How many lines of the field a reply may have. 1 (the default): the last line counts. More: each
   *  line is an answer, every one is kept, and the check refuses more than this many. */
  lines?: number;
  /** Other labels a line of the field may start with, kept in its answer: with "region" here, the
   *  line "region: Europe" is the answer "region: Europe". The fields' own names come first. */
  otherLabels?: readonly string[];
};

export type Form = {
  /** The form: what it is for, and a line for each field with its choices. The question, the
   *  earlier turn and the closing line are added by askForm. */
  body: string;
  fields: readonly FormField[];
  /** A line for a second ask's note, after the refused answers: what to write when no choice fits. */
  noFit?: string;
};

/** A reply's answers: each field's lines as written, without markup. A field with no line is absent. */
export type FormAnswers = Record<string, string[]>;

/** An answer the check refused. */
export type FormMiss = {
  field: string;
  /** The answer as written; "" when the reply had none. */
  value: string;
  /** Why, as words that follow the answer: "is not a choice". */
  reason: string;
  /** What to pick instead, the closest first. */
  choices?: string[];
};

/** What a check makes of a reply's answers: the picks, or what is wrong with them. */
export type FormCheck<T> = { picks: T } | { misses: FormMiss[] };

/** Why a form was given up. */
export type FormSkip = "too long" | "unreadable" | "cut off" | "missed twice" | "error";

export type FormResult<T> = {
  /** "filled": the check took a reply's answers. "skipped": the form was given up. */
  outcome: "filled" | "skipped";
  /** The check's picks, when filled. */
  picks?: T;
  /** The answers read: after a second ask, its reply's answers over the first reply's. */
  answers: FormAnswers;
  /** The requests sent: 0 (the form did not fit), 1 or 2. */
  asks: number;
  /** Every refused answer, with the ask it came from. */
  misses: Array<FormMiss & { ask: number }>;
  /** Why the form was given up. */
  reason?: FormSkip;
  /** The error's message, for reason "error". */
  error?: string;
};

/** What askForm needs of the question: the loop's QuestionContext has all of it. */
export type FormQuestion = Pick<
  QuestionContext,
  "model" | "contextTokens" | "userText" | "messages" | "tokenScale" | "signal" | "addUsage"
>;

/** The most a form's reply may take: 160 tokens with an adapter that switches thinking off, else
 *  600 or an eighth of the window, whichever is less; never more than the model's own limit. */
export function formOutputTokens(model: ModelAdapter, contextTokens: number): number {
  const most =
    model.capabilities.switchesThinkingOff === true
      ? FORM_OUTPUT_TOKENS
      : Math.min(THINKING_FORM_OUTPUT_TOKENS, Math.floor(contextTokens / 8));
  const own = model.capabilities.outputTokens;
  const capped = typeof own === "number" && Number.isFinite(own) && own >= 1 ? Math.min(most, Math.floor(own)) : most;
  return Math.max(1, capped);
}

const scaleOf = (question: FormQuestion): number => {
  const scale = question.tokenScale;
  return typeof scale === "number" && Number.isFinite(scale) && scale > 0 ? scale : 1;
};

/** A form request in scaled tokens, counted as the loop counts its own. */
function requestTokens(messages: readonly ModelMessage[], scale: number): number {
  let tokens = estimateSystemTokens(FORM_SYSTEM) + REPLY_TOKENS;
  for (const message of messages) tokens += estimateMessageTokens(message);
  return Math.ceil(tokens * scale);
}

const userMessage = (text: string): ModelTextMessage => ({ role: "user", parts: [{ text }] });

/** "a, b and c". */
function listed(names: readonly string[]): string {
  return names.length <= 1 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
}

/** A text on one line, cut to `most` characters with "…". */
function oneLine(text: string, most: number): string {
  const flat = text.replace(/\s+/g, " ").trim();
  return flat.length > most ? `${sliceWhole(flat, most - 1).trimEnd()}…` : flat;
}

/** The question for the form's quotes: no run of three quotes inside, and its two ends when long. */
function quoted(text: string): string {
  const plain = text.replace(/"{3,}/g, '"').trim();
  if (plain.length <= QUESTION_CHARACTERS) return plain;
  const half = Math.floor((QUESTION_CHARACTERS - 1) / 2);
  let tail = plain.slice(plain.length - half);
  if (/^[\udc00-\udfff]/.test(tail)) tail = tail.slice(1);
  return `${sliceWhole(plain, half).trimEnd()}…${tail.trimStart()}`;
}

function textOf(message: ChatMessage): string {
  if (message.role === "tools") return "";
  return "parts" in message ? message.parts.map((part) => part.text).join("\n") : message.text;
}

/** The turn before the latest question: the user's question, and the last answer after it. */
function earlierTurn(messages: readonly ChatMessage[]): { question?: string; answer?: string } {
  let latest = messages.length - 1;
  while (latest >= 0 && messages[latest]!.role !== "user") latest--;
  let answer: string | undefined;
  for (let at = latest - 1; at >= 0; at--) {
    const message = messages[at]!;
    const text = (message.role === "user" ? textOf(message) : stripThinkTags(textOf(message))).trim();
    if (!text) continue;
    if (message.role === "user") return { question: text, ...(answer ? { answer } : {}) };
    answer ??= text;
  }
  return answer ? { answer } : {};
}

/** " For filters, write a line for each answer, up to 3.": a sentence for each field of several lines. */
const severalLines = (fields: readonly FormField[]): string =>
  fields
    .filter((field) => (field.lines ?? 1) > 1)
    .map((field) => ` For ${field.name}, write a line for each answer, up to ${Math.trunc(field.lines!)}.`)
    .join("");

function closingLine(fields: readonly FormField[]): string {
  return `Reply with a line for each field: ${listed(fields.map((field) => field.name))}. Write each as the field's name, a colon and your answer.${severalLines(fields)}`;
}

/** The text of a form's first request: the body, the earlier turn, the question, and how to reply. */
export function formText(question: FormQuestion, form: Form): string {
  const earlier = earlierTurn(question.messages ?? []);
  return [
    form.body.trim(),
    "",
    ...(earlier.question ? [`Earlier question: ${oneLine(earlier.question, EARLIER_CHARACTERS)}`] : []),
    ...(earlier.answer ? [`Earlier answer: ${oneLine(earlier.answer, EARLIER_CHARACTERS)}`] : []),
    `Question: """${quoted(question.userText)}"""`,
    "",
    closingLine(form.fields),
  ].join("\n");
}

/** Whether a form's first request fits: at most half the window, and room left under the loop's
 *  request limit for the reply and a second ask's note. */
export function formFits(question: FormQuestion, form: Form): boolean {
  const room = Math.min(
    Math.floor(question.contextTokens / 2),
    requestTokensFor(question.contextTokens) - formOutputTokens(question.model, question.contextTokens) - NOTE_TOKENS,
  );
  return requestTokens([userMessage(formText(question, form))], scaleOf(question)) <= room;
}

/** A mark a line may start with: a list item's ("-", "*", "•", "+", "1.", "1)") or a quote's (">"). */
const LINE_MARKER = /^(?:[-*•+>]|\d{1,2}[.)])\s+/;
/** Markup a whole line may be wrapped in: bold, italic, code. */
const LINE_MARKS = ["**", "__", "*", "_", "`"] as const;
/** Marks of writing direction, which a reply may put at the ends of a line or an answer. */
const DIRECTION_EDGES = /^[\s\u200e\u200f\u061c]+|[\s\u200e\u200f\u061c]+$/g;
/** Markup and quotes at the ends of a label. */
const LABEL_EDGES = /^[\s*_`#>"'“”‘’\u200e\u200f\u061c]+|[\s*_`#"'“”‘’\u200e\u200f\u061c]+$/g;
const WRAPPERS: ReadonlyArray<readonly [string, string]> = [
  ["**", "**"],
  ["__", "__"],
  ["*", "*"],
  ["`", "`"],
  ['"', '"'],
  ["'", "'"],
  ["“", "”"],
];

/** A line without its list and quote marks, and without markup around the whole of it: whether it
 *  had a mark, and its text. */
function bareLine(line: string): { text: string; marked: boolean } {
  let text = line.replace(DIRECTION_EDGES, "");
  let marked = false;
  for (let mark = LINE_MARKER.exec(text); mark; mark = LINE_MARKER.exec(text)) {
    text = text.slice(mark[0].length).trimStart();
    marked = true;
  }
  for (const mark of LINE_MARKS) {
    const inside = text.slice(mark.length, text.length - mark.length);
    if (text.length > 2 * mark.length && text.startsWith(mark) && text.endsWith(mark) && !inside.includes(mark)) {
      return { text: inside.trim(), marked };
    }
  }
  return { text, marked };
}

/** A line's label and answer, either side of its first ":" or "=" ("==" too). */
function labeled(line: string): { label: string; answer: string } | undefined {
  const found = /^([^:=]*?)\s*(?::|==?)(?!=)\s*(.*)$/.exec(line);
  return found && found[1]!.replace(LABEL_EDGES, "") ? { label: found[1]!, answer: found[2]! } : undefined;
}

/** How labels are compared: without markup and quotes at their ends, a part in brackets after them,
 *  and case. */
const labelKey = (label: string): string =>
  foldCase(composed(label.replace(/\s*\([^()]*\)\s*$/, "").replace(LABEL_EDGES, "").replace(/\s+/g, " ").trim()));

/** Whether a label names a field: case aside, and an "s" more or less. */
function names(field: FormField, key: string): boolean {
  const name = labelKey(field.name);
  return key === name || key === `${name}s` || `${key}s` === name;
}

/** The field a label names: by the field's name; after a sentence copied before it ("… lines only.
 *  operation"); or by its first word, then "by" or a number ("group by", "filter 1"). */
function fieldOf(fields: readonly FormField[], key: string): FormField | undefined {
  const named = (text: string) => fields.find((field) => names(field, text));
  const own = named(key);
  if (own) return own;
  const sentence = key.split(/[.!?]\s+/).at(-1)!;
  const afterSentence = sentence !== key ? named(sentence) : undefined;
  if (afterSentence) return afterSentence;
  const [first, ...rest] = key.split(/[\s_-]+/);
  return rest.length === 1 && /^(?:by|#?\d{1,2})$/.test(rest[0]!) ? named(first!) : undefined;
}

/** The field one of whose other labels a label is. */
const otherOf = (fields: readonly FormField[], key: string): FormField | undefined =>
  fields.find((field) => field.otherLabels?.some((label) => labelKey(label) === key));

/** An answer without the markup around it: bold, code, quotes, and the comma of a line of JSON. */
function unwrapped(value: string): string {
  let text = value.replace(DIRECTION_EDGES, "").replace(/^[*_]+\s+/, "");
  if (/^["'“].*["'”],$/.test(text)) text = text.slice(0, -1);
  for (let changed = true; changed; ) {
    changed = false;
    for (const [open, close] of WRAPPERS) {
      if (text.length > open.length + close.length && text.startsWith(open) && text.endsWith(close)) {
        text = text.slice(open.length, text.length - close.length).trim();
        changed = true;
      }
    }
  }
  return text;
}

/** The answers on a line: the line's answer, or the items of a JSON list (["Europe", "Q1"]). */
function answersOn(value: string): string[] {
  const text = value.trim().replace(/^(\[.*\]),$/, "$1");
  if (text.startsWith("[") && text.endsWith("]")) {
    try {
      const items: unknown = JSON.parse(text);
      if (Array.isArray(items) && items.every((item) => typeof item === "string" || typeof item === "number")) {
        return items.map((item) => String(item).trim());
      }
    } catch {
      // Not JSON: the answer as written.
    }
  }
  return [unwrapped(text)];
}

/** Adds a line's answers to a field's: the last counts for a field of one line. */
function add(answers: FormAnswers, field: FormField, items: readonly string[]): void {
  if ((field.lines ?? 1) <= 1) answers[field.name] = [items.at(-1) ?? ""];
  else (answers[field.name] ??= []).push(...items.filter(Boolean));
}

/** A field's line with no answer: a field of one line gets "", one of several no line yet. */
function opened(answers: FormAnswers, field: FormField): void {
  if ((field.lines ?? 1) <= 1) answers[field.name] = [""];
  else answers[field.name] ??= [];
}

/** The answers of a reply written as a JSON object: {"operation": "sum", "filters": ["Europe"]}. */
function readJson(text: string, fields: readonly FormField[]): FormAnswers | undefined {
  const start = text.indexOf("{");
  const end = text.lastIndexOf("}");
  if (start === -1 || end <= start) return undefined;
  let object: unknown;
  try {
    object = JSON.parse(text.slice(start, end + 1));
  } catch {
    return undefined;
  }
  if (!object || typeof object !== "object" || Array.isArray(object)) return undefined;
  const answers: FormAnswers = {};
  let found = false;
  for (const [label, given] of Object.entries(object)) {
    const key = labelKey(label);
    const items = (Array.isArray(given) ? given : [given]).map((item) =>
      item === null ? "none" : typeof item === "object" ? JSON.stringify(item) : String(item).trim(),
    );
    const field = fieldOf(fields, key);
    if (field) {
      found = true;
      opened(answers, field);
      add(answers, field, items);
      continue;
    }
    const other = otherOf(fields, key);
    if (other) add(answers, other, items.map((item) => `${label.trim()}: ${item}`));
  }
  return found ? answers : undefined;
}

/** A reply as read: its answers, and its other "label: answer" lines, which named no field. */
type ReadReply = { answers: FormAnswers; unread: string[] };

/** The field a line's label names, by its name or one of its other labels. */
function fieldOfLine(fields: readonly FormField[], line: string): FormField | undefined {
  const parts = labeled(line);
  if (!parts) return undefined;
  const key = labelKey(parts.label);
  return fieldOf(fields, key) ?? otherOf(fields, key);
}

/**
 * The field a segment of a line starts: the field its label names by the field's own name (an "s"
 * more or less) or as "<name> by". Not a label that is one of the other labels of the field the line
 * is in ("group" for a filters line, when a column is named group): "group: B" is then a filter. Not a
 * field's name with a number ("Group 2"), which may be a value.
 */
function startOf(fields: readonly FormField[], segment: string, current: FormField): FormField | undefined {
  const parts = labeled(segment.trim());
  if (!parts) return undefined;
  const key = labelKey(parts.label);
  if (current.otherLabels?.some((label) => labelKey(label) === key)) return undefined;
  const named = (text: string) => fields.find((field) => names(field, text));
  const [first, ...rest] = key.split(/[\s_-]+/);
  return named(key) ?? (rest.length === 1 && rest[0] === "by" ? named(first!) : undefined);
}

/**
 * A line that holds the lines of several fields, as "operation: count; column: 2; group: 4": one line
 * for each, split before each ";" that a field's label and a colon or "=" follow (startOf), when one of
 * them is another field's. A line such as "filters: Europe; Q1" or "filters: region: Europe; quarter:
 * Q1" is one line, and so is "filters: status: Open; group: B" when a column is named group.
 */
function linesOf(line: string, fields: readonly FormField[]): string[] {
  const segments = line.split(";");
  const own = segments.length > 1 ? fieldOfLine(fields, line) : undefined;
  if (!own) return [line];
  const lines = [segments[0]!.trim()];
  let current = own;
  let other = false;
  for (const segment of segments.slice(1)) {
    const field = startOf(fields, segment, current);
    if (!field) {
      lines[lines.length - 1] += `;${segment}`;
      continue;
    }
    lines.push(segment.trim());
    current = field;
    if (field !== own) other = true;
  }
  return other ? lines : [line];
}

function readReply(text: string, fields: readonly FormField[]): ReadReply | undefined {
  const json = readJson(text, fields);
  if (json) return { answers: json, unread: [] };
  const answers: FormAnswers = {};
  const unread: string[] = [];
  let found = false;
  // The field whose answers may go on under its line: one whose line had no answer takes the lines
  // after it, up to the next field's line; one of several lines takes list items and lines indented
  // under it.
  let open: { field: FormField; indent: number; empty: boolean } | undefined;
  for (const raw of text.split(/\r\n|\r|\n/)) {
    const visible = removeInvisible(raw);
    if (!visible.trim()) continue;
    const indent = visible.length - visible.trimStart().length;
    const { text: whole, marked } = bareLine(visible);
    for (const line of linesOf(whole, fields)) {
      const parts = labeled(line);
      const key = parts ? labelKey(parts.label) : "";
      const field = parts ? fieldOf(fields, key) : undefined;
      if (field && parts) {
        found = true;
        const items = answersOn(parts.answer).filter(Boolean);
        opened(answers, field);
        add(answers, field, items);
        open = { field, indent, empty: items.length === 0 };
        continue;
      }
      const other = parts ? otherOf(fields, key) : undefined;
      if (other && parts) {
        add(answers, other, [`${parts.label.replace(LABEL_EDGES, "")}: ${unwrapped(parts.answer)}`]);
        continue;
      }
      const several = open !== undefined && (open.field.lines ?? 1) > 1;
      if (open && (open.empty || (several && (marked || indent > open.indent)))) {
        add(answers, open.field, answersOn(line));
        if (!several) open = undefined;
        continue;
      }
      if (parts && parts.answer.trim()) unread.push(line);
    }
  }
  return found ? { answers, unread } : undefined;
}

/**
 * The answers of a reply: its "field: answer" lines (or "field = answer", or a JSON object), without
 * list marks and markup, the field's name in any case. A line that holds the lines of several fields
 * ("operation: count; column: 2") is read as one line for each. A field of several lines also takes
 * the lines under it, and the lines of its other labels. Other lines are left out. undefined when no
 * line names a field.
 */
export function readFormReply(text: string, fields: readonly FormField[]): FormAnswers | undefined {
  return readReply(text, fields)?.answers;
}

/** How a line is compared with the lines of the form: without marks and markup, case aside. */
const lineKey = (line: string): string => foldCase(composed(bareLine(removeInvisible(line)).text.replace(/\s+/g, " ").trim()));

/** The lines of a form's text that a reply may copy, and that are no answer: all but a line of one
 *  word, a colon and one word (as "group: none", when that is the only choice). */
function copiable(text: string): Set<string> {
  const keys = new Set<string>();
  for (const line of text.split("\n")) {
    const key = lineKey(line);
    const parts = labeled(bareLine(line).text);
    const oneWord = parts !== undefined && /^\S+$/.test(parts.label.trim()) && /^\S+$/.test(parts.answer.trim());
    if (key && !oneWord) keys.add(key);
  }
  return keys;
}

/** A refused answer, quoted for a note. */
const echo = (value: string): string => `"${sliceWhole(value.replace(/[<>{}]/g, ""), ECHO_CHARACTERS)}"`;

/** The note of a second ask: each refused answer, why, and what to pick instead. */
function noteText(misses: readonly FormMiss[], form: Form, withChoices: boolean): string {
  const lines = ["These answers do not fit the form:"];
  for (const miss of misses) {
    let line = miss.value ? `- ${miss.field}: ${echo(miss.value)} ${miss.reason}.` : `- ${miss.field}: ${miss.reason}.`;
    if (withChoices && miss.choices && miss.choices.length > 0) line += ` Choose from: ${miss.choices.join("; ")}.`;
    lines.push(line);
  }
  if (form.noFit) lines.push(form.noFit);
  lines.push(`Reply again with a line for each field: ${listed(form.fields.map((field) => field.name))}.${severalLines(form.fields)}`);
  return lines.join("\n");
}

const errorText = (error: unknown): string => oneLine(error instanceof Error ? error.message : String(error), 200);

/**
 * Asks the model to fill in `form`, and reads its reply with `check`, which also gets the reply's
 * other "label: answer" lines. Each request is one `send` with `purpose: "form"`, temperature 0,
 * thinking off and no tools, and at most formOutputTokens of output; its usage goes to
 * `question.addUsage`. Lines of the form that a reply copies are no answer. When the check refuses an
 * answer, the form is sent again with the reply and a note on each refused answer; the second reply's
 * answers go over the first's, so a field it leaves out keeps its first answer. A second miss gives
 * the form up, as does a reply with no form lines, one cut off before every field had a line, or an
 * error (of the model or the check). An abort is thrown. No request goes over the loop's request
 * limit (requestTokensFor).
 */
export async function askForm<T>(
  question: FormQuestion,
  form: Form,
  check: (answers: FormAnswers, ask: number, unread: readonly string[]) => FormCheck<T>,
): Promise<FormResult<T>> {
  const { model, signal } = question;
  signal?.throwIfAborted();
  const scale = scaleOf(question);
  const limit = requestTokensFor(question.contextTokens);
  const maxOutputTokens = formOutputTokens(model, question.contextTokens);
  const firstText = formText(question, form);
  const first = userMessage(firstText);
  const copied = copiable(firstText);
  const misses: Array<FormMiss & { ask: number }> = [];
  let answers: FormAnswers = {};
  const skipped = (asks: number, reason: FormSkip, error?: string): FormResult<T> => ({
    outcome: "skipped",
    answers,
    asks,
    misses,
    reason,
    ...(error !== undefined ? { error } : {}),
  });
  if (requestTokens([first], scale) > limit) return skipped(0, "too long");

  let messages: ModelMessage[] = [first];
  for (let ask = 1; ; ask++) {
    let reply: ModelReply;
    try {
      reply = await model.send(
        { system: FORM_SYSTEM, messages, maxOutputTokens, temperature: 0, thinking: "off", purpose: "form" },
        signal ? { signal } : undefined,
      );
    } catch (error) {
      signal?.throwIfAborted();
      return skipped(ask, "error", errorText(error));
    }
    question.addUsage(reply.usage ?? {});
    signal?.throwIfAborted();

    // Thinking is left out. A reply cut off may end in half a line: that line is left out, and the
    // reply counts only when every field still has a line.
    const visible = extractThinkingAndText(reply.text ?? "").text.trim();
    const cut = reply.finish === "cut" || reply.finishReason === "length";
    const whole = cut ? visible.split("\n").slice(0, -1) : visible.split("\n");
    const read = readReply(whole.filter((line) => !copied.has(lineKey(line))).join("\n"), form.fields);
    if (!read) return skipped(ask, cut ? "cut off" : "unreadable");
    answers = ask === 1 ? read.answers : { ...answers, ...read.answers };
    if (cut && form.fields.some((field) => !answers[field.name])) return skipped(ask, "cut off");

    let checked: FormCheck<T>;
    try {
      checked = check(answers, ask, read.unread);
    } catch (error) {
      signal?.throwIfAborted();
      return skipped(ask, "error", errorText(error));
    }
    if ("picks" in checked) return { outcome: "filled", picks: checked.picks, answers, asks: ask, misses };
    if (checked.misses.length === 0) return skipped(ask, "error", "The check refused the answers without a miss.");
    misses.push(...checked.misses.map((miss) => ({ ...miss, ask })));
    if (ask >= 2) return skipped(ask, "missed twice");

    // One conversation: the same form, the reply's text, and the note, whose lines are no answer either.
    const again = (withChoices: boolean): ModelMessage[] => [
      first,
      { role: "assistant", parts: [{ text: visible }] },
      userMessage(noteText(checked.misses, form, withChoices)),
    ];
    messages = again(true);
    if (requestTokens(messages, scale) > limit) messages = again(false);
    if (requestTokens(messages, scale) > limit) return skipped(ask, "too long");
    const note = messages[2]!;
    if (note.role !== "tools") for (const key of copiable(note.parts[0]!.text)) copied.add(key);
  }
}
