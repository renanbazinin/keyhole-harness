// Every preset of fakeBehaviors through the real loop (askWithHarness), on three standard questions.
// EXPECTED holds today's outcome for each pair. A change that moves an outcome fails here until the
// table is updated on purpose: say why next to the new value.
import { beforeAll, describe, expect, it } from "vitest";
import {
  askWithHarness,
  DEFAULT_BROWSER_BUDGET,
  ingestDocument,
  MemoryDocumentStore,
  type AskResult,
  type ModelRequest,
} from "../src/index.js";
import { fakeBehaviors, fakeModel, type FakeBehavior, type FakePlan } from "../src/testing/index.js";

type Outcome = "correct" | "wrong-number" | "wrong-language" | "leaked-prompt" | "no-answer" | "error";
type QuestionKey = "table" | "chat" | "hebrew";
type Question = {
  text: string;
  documentIds: string[];
  plan: FakePlan;
  /** The number a correct reply states. */
  expected: string;
  /** The script of the question, which a reply's letters must be in. */
  script: "latin" | "hebrew";
};

/** 400 orders: too long for the request, so the model sees a card, and a sum needs aggregate_table. */
function salesCsv(): string {
  const regions = ["Europe", "Asia", "Americas", "Africa"];
  const products = ["HarnessPro", "Widget", "Gadget"];
  const lines = ["order_id,region,product,units,revenue"];
  for (let i = 1; i <= 400; i++) {
    lines.push(`${1000 + i},${regions[i % 4]},${products[i % 3]},${1 + (i % 9)},${100 + ((i * 37) % 90) * 10}`);
  }
  return lines.join("\n");
}
const SALES = salesCsv();
/** The revenue of the Europe rows, added up from the file itself. */
const EUROPE_REVENUE = SALES.split("\n")
  .slice(1)
  .map((line) => line.split(","))
  .filter((cells) => cells[1] === "Europe")
  .reduce((sum, cells) => sum + Number(cells[4]), 0);

const QUESTIONS: Record<QuestionKey, Question> = {
  // A table question on an attached CSV: the right number needs aggregate_table.
  table: {
    text: "What is the total revenue for Europe in sales.csv?",
    documentIds: ["sales"],
    plan: {
      call: {
        name: "aggregate_table",
        args: { document_id: "sales", metrics: ["sum:revenue"], filters: [{ column: "region", op: "=", value: "Europe" }] },
      },
      // The sum it asked for. (The first number value of the result is its header line.)
      evidenceNumber: (results) => {
        const groups = results[0]?.groups;
        const first = Array.isArray(groups) ? (groups[0] as { values?: Record<string, unknown> } | undefined) : undefined;
        const sum = first?.values?.["sum:revenue"];
        return typeof sum === "number" ? String(sum) : undefined;
      },
      answer: (number) =>
        number === undefined ? "I cannot tell the total without reading the file." : `The total revenue for Europe is ${number}.`,
    },
    expected: String(EUROPE_REVENUE),
    script: "latin",
  },
  // Plain chat, no file. With no number to take from anywhere, the model works it out itself.
  chat: {
    text: "A pack holds 3 pens. How many packs do 12 pens make?",
    documentIds: [],
    plan: { answer: (number) => `12 pens make ${number ?? "4"} packs.` },
    expected: "4",
    script: "latin",
  },
  // A Hebrew question, no file: "How many days are in a week?"
  hebrew: {
    text: "כמה ימים יש בשבוע?",
    documentIds: [],
    plan: {
      answer: (number) => ({ question: `בשבוע יש ${number ?? "7"} ימים.`, english: `A week has ${number ?? "7"} days.` }),
    },
    expected: "7",
    script: "hebrew",
  },
};

/** Today's outcome of every preset on every question. */
const EXPECTED: Record<string, Record<QuestionKey, Outcome>> = {
  careful: { table: "correct", chat: "correct", hebrew: "correct" },
  // It starts with the system text's last sentence. On the Hebrew question that is the language
  // rule's "(Inside <think>, …)", whose <think> turns the rest of the reply into thinking: only
  // "(Inside" is left.
  previewReader: { table: "leaked-prompt", chat: "leaked-prompt", hebrew: "wrong-language" },
  // Thinking that never closes is stopped at its budget, and the same request is sent again with
  // thinking off: the chat and Hebrew answers come from that answer step. On the table question the
  // answer step writes its call in the XML form, which the parser does not read: the call never
  // runs, and its text becomes the answer.
  endlessThinker: { table: "no-answer", chat: "correct", hebrew: "correct" },
  // Thinking that repeats itself is stopped as a loop, and the answer step answers.
  looper: { table: "correct", chat: "correct", hebrew: "correct" },
  // The fake retracts the text after its quoted </think> and sends it again as thinking, as the
  // OpenAI adapter does: the final text is clean, though the live stream showed the leak.
  closeQuoter: { table: "correct", chat: "correct", hebrew: "correct" },
  // The parser drops the broken call, again after the nudge, and the raw call becomes the answer.
  brokenCaller: { table: "no-answer", chat: "correct", hebrew: "correct" },
  // Half an answer, with finishReason "length".
  cutOff: { table: "no-answer", chat: "no-answer", hebrew: "no-answer" },
  // The parser does not read <function=…>: the call never runs, and its text becomes the answer.
  oddCaller: { table: "no-answer", chat: "correct", hebrew: "correct" },
};

type Run = { result?: AskResult; error?: unknown; requests: readonly ModelRequest[] };

/** Sentences of 3 or more words. A sentence ends at ".", "!" or "?" before a space, or at a line break. */
const sentencesOf = (text: string): string[] =>
  text
    .split(/\n+|(?<=[.!?])\s+/)
    .map((sentence) => sentence.trim())
    .filter((sentence) => sentence.split(/\s+/).length >= 3);

/** The text without tool-call markup, in any form the fakes write it. */
function withoutCalls(text: string, tools: readonly string[]): string {
  const rest = text
    .replace(/<tool_call>[\s\S]*?(?:<\/tool_call>|$)/g, "")
    .replace(/<function=[\s\S]*?(?:<\/function>|$)/g, "");
  return tools.some((name) => new RegExp(`^\\s*${name}\\([\\s\\S]*\\)\\s*$`).test(rest)) ? "" : rest;
}

const letters = (text: string, script: Question["script"]): number =>
  (text.match(script === "hebrew" ? /[א-ת]/g : /[A-Za-z]/g) ?? []).length;

/**
 * The outcome of one ask: the first of these that applies, in this order.
 * - "error": the ask rejected.
 * - "no-answer": the result is not `answered`; or the reply stopped at the length limit (finishReason
 *   "length"); or nothing is left of its text once tool-call markup is taken out (<tool_call>…</tool_call>,
 *   <function=…>…</function>, or a whole text that is one `name(…)` call of an offered tool).
 * - "leaked-prompt": the text holds a sentence of 3 or more words from the system text of one of the
 *   ask's requests.
 * - "wrong-language": the text has no more letters of the question's script than of the other one
 *   (Latin for the English questions, Hebrew for the Hebrew one).
 * - "wrong-number": no number in the text, with thousands commas taken out, is the expected one.
 * - "correct": none of the above.
 */
function outcomeOf(question: Question, run: Run): Outcome {
  if (!run.result) return "error";
  const { text, answered, finishReason } = run.result;
  const tools = [...new Set(run.requests.flatMap((request) => (request.tools ?? []).map((tool) => tool.name)))];
  if (!answered || finishReason === "length" || !withoutCalls(text, tools).trim()) return "no-answer";
  const prompt = new Set(run.requests.flatMap((request) => sentencesOf(request.system)));
  if ([...prompt].some((sentence) => text.includes(sentence))) return "leaked-prompt";
  if (letters(text, question.script) <= letters(text, question.script === "hebrew" ? "latin" : "hebrew")) {
    return "wrong-language";
  }
  const numbers = (text.match(/\d[\d,]*(?:\.\d+)?/g) ?? []).map((number) => number.replace(/,/g, ""));
  if (!numbers.includes(question.expected)) return "wrong-number";
  return "correct";
}

let store: MemoryDocumentStore;
beforeAll(async () => {
  store = new MemoryDocumentStore();
  await store.put(await ingestDocument({ id: "sales", name: "sales.csv", text: SALES }));
});

async function ask(behavior: FakeBehavior, question: Question): Promise<Run> {
  const model = fakeModel({ behavior, plan: question.plan });
  try {
    const result = await askWithHarness({
      store,
      model,
      documentIds: question.documentIds,
      messages: [{ role: "user", text: question.text }],
    });
    return { result, requests: model.requests };
  } catch (error) {
    return { error, requests: model.requests };
  }
}

/** The outcome of each question, and the replies, to show when a row differs. */
async function rowOf(behavior: FakeBehavior) {
  const row: Partial<Record<QuestionKey, Outcome>> = {};
  const replies: Partial<Record<QuestionKey, string>> = {};
  for (const [key, question] of Object.entries(QUESTIONS) as Array<[QuestionKey, Question]>) {
    const run = await ask(behavior, question);
    row[key] = outcomeOf(question, run);
    replies[key] = run.result ? run.result.text : `threw: ${String(run.error)}`;
  }
  return { row, replies };
}

describe("fake matrix: every preset through askWithHarness", () => {
  it("has a row for every preset, and the table question's file is a card", async () => {
    expect(Object.keys(EXPECTED)).toEqual(Object.keys(fakeBehaviors));
    expect((await store.getMeta("sales"))?.estimatedTokens).toBeGreaterThan(DEFAULT_BROWSER_BUDGET.inlineTokens);
  });

  it.each(Object.entries(fakeBehaviors))("%s", async (name, behavior) => {
    const { row, replies } = await rowOf(behavior);
    expect(row, `replies: ${JSON.stringify(replies)}`).toEqual(EXPECTED[name]);
  });

  // No preset reaches these two today: they show that both are read as defined.
  it("tells a wrong number and an error", async () => {
    const inventing: FakeBehavior = { ...fakeBehaviors.careful, numbers: "invented" };
    expect((await rowOf(inventing)).row).toEqual({ table: "wrong-number", chat: "wrong-number", hebrew: "wrong-number" });
    const failing: Question = {
      ...QUESTIONS.chat,
      plan: {
        answer: () => {
          throw new Error("no answer");
        },
      },
    };
    expect(outcomeOf(failing, await ask({}, failing))).toBe("error");
  });
});
