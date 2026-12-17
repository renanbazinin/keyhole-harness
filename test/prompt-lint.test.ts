// The prompt lint (roadmap step 0). Small models copy what they are shown: a control tag in a prompt
// ends their thinking early, and a fill-in example such as "(filename L123)" turns up in their
// answers. So no text that the harness sends to a model may hold one. test/helpers/prompt-texts.ts
// collects the texts; RULES says what is looked for, and why.
//
// KNOWN lists the violations that are there today, each with the roadmap step that removes it. The
// test fails on a violation that is not in KNOWN, and on a KNOWN entry that no longer occurs: when a
// step lands, its entries go, so the list only shrinks.
import { beforeAll, describe, expect, it } from "vitest";
import { collectSentTexts, type SentText } from "./helpers/prompt-texts.js";

/** What logTemplate (src/files/analyze.ts) writes in place of numbers, ids, addresses, codes and quoted text. */
const MASKS = "n|id|ip|hex|s";
/** Tags of formats a model must see: tool calls and their results, and the parts and notes of a whole-file read. */
const FORMAT_TAGS = "tool_call|tool_response|part|notes";
/** Tags that other rules look for. */
const RULE_TAGS = "think|thinking|start_of_turn|end_of_turn|bos|eos";

/**
 * What the lint looks for, and why a model goes wrong on it. angle-placeholder leaves MASKS and
 * RULE_TAGS to their own rules in any case, so those rules match any case too: else `<ID>` or `<BOS>`
 * would pass every rule.
 */
const RULES = [
  {
    name: "think-tag",
    pattern: /<\/?think(?:ing)?>/gi,
    reason: "a model's thinking ends at the first </think> it writes, and models write the tags they are shown",
  },
  {
    name: "template-token",
    pattern: /<\|[^|\s]{1,40}\|>|<\/?(?:start_of_turn|end_of_turn|bos|eos)>|<\/s>|\[\/?INST\]/gi,
    reason: "a chat-template token in a text reads as the edge of a turn",
  },
  {
    name: "mask-placeholder",
    pattern: new RegExp(`<(?:${MASKS})>`, "gi"),
    reason: "masked log text is not in the file, and models quote <n> or <ip> as if they were values",
  },
  {
    name: "sample-citation",
    pattern: /\((?:[^()\s]+ )?L\d+(?:-L?\d+)?\)/g,
    reason: "models copy a sample citation, so their answers cite line 123 of a file named filename",
  },
  {
    name: "line-placeholder",
    pattern: /\bLn{2,}\b/gi,
    reason: "models copy a placeholder line number, so their answers cite Lnnn",
  },
  {
    name: "ellipsis-object",
    pattern: /\{\s*(?:\.\.\.|…)\s*\}/g,
    reason: "models copy a literal {...} from a format example into their calls, and it is not JSON",
  },
  {
    name: "angle-placeholder",
    pattern: new RegExp(`<(?!(?:${MASKS}|${FORMAT_TAGS}|${RULE_TAGS})>)[a-z][a-z0-9 _-]*>`, "gi"),
    reason: "models copy a <placeholder> of a format line with its brackets",
  },
] as const;

type RuleName = (typeof RULES)[number]["name"];

/** A violation that is there today: its rule, a text around it, where it comes from, and the roadmap step that removes it. */
type Known = { rule: RuleName; text: string; source: string; step: string };

/** Where the log cards' masked lines come from. Their text is the lint's own log (test/helpers/prompt-texts.ts). */
const LOG_CARD = "src/files/analyze.ts:205-209, put on the card by src/files/plan.ts:241";
const NO_STEP = "none (no step plans it yet)";

const KNOWN: readonly Known[] = [
  { rule: "think-tag", text: "(Inside <think>, you may think briefly", source: "src/core/language.ts:16", step: "step 5" },
  { rule: "mask-placeholder", text: "ERROR db pool exhausted host=<ip> request=<id> code=<hex> <s> after <n> ms", source: LOG_CARD, step: "step 2" },
  { rule: "mask-placeholder", text: "WARN slow query on shard <n> took <n> ms", source: LOG_CARD, step: "step 2" },
  // Whole sentences where the words around a violation are common ("with (filename L123) citations"):
  // a new prompt that reuses the words is then a new violation, not one of these.
  {
    rule: "sample-citation",
    text: "Write your final answer now using only the evidence gathered above, citing lines like (filename L123).",
    source: "src/files/ask.ts:13",
    step: "step 4",
  },
  {
    rule: "sample-citation",
    text: "Write a concise, grounded answer in plain text with (filename L123) citations.",
    source: "src/files/ask.ts:19",
    step: "step 4",
  },
  { rule: "sample-citation", text: "Cite evidence as (filename L123) or (filename L10-L20)", source: "src/files/plan.ts:316", step: "step 4" },
  {
    rule: "line-placeholder",
    text: "Write your final grounded answer now with (filename Lnnn) citations.",
    source: "src/adapters/webllm.ts:1062",
    step: "step 4",
  },
  { rule: "ellipsis-object", text: '"arguments": {...}}</tool_call>', source: "src/adapters/webllm.ts:1056", step: "none (step 3 was dropped)" },
  // Found by this lint, beyond the roadmap's list.
  {
    rule: "sample-citation",
    text: "Write concise notes on everything in <part> relevant to the task. Cite lines like (L123).",
    source: "src/files/map-reduce.ts:191",
    step: NO_STEP,
  },
  {
    rule: "angle-placeholder",
    text: '{"line": 123, "label": "<label>", "value": "<value>", "quote": "<exact words from line 123>"}',
    source: "src/files/map-reduce.ts:211",
    step: NO_STEP,
  },
  {
    rule: "angle-placeholder",
    text: '{"line": 123, "value": "<value>", "quote": "<exact words from line 123>"}',
    source: "src/files/map-reduce.ts:212",
    step: NO_STEP,
  },
  { rule: "angle-placeholder", text: "NEWS: <topic>", source: "src/web/plugin.ts:82", step: "none (web search is paused)" },
  { rule: "angle-placeholder", text: "SEARCH: <query>", source: "src/web/plugin.ts:83", step: "none (web search is paused)" },
];

/** A match of a rule in a sent text, with the KNOWN entries that cover it. */
type Violation = { rule: RuleName; match: string; at: number; text: string; where: readonly string[]; known: Known[] };

function lint(texts: readonly SentText[]): Violation[] {
  return texts.flatMap(({ text, where }) =>
    RULES.flatMap((rule) =>
      [...text.matchAll(rule.pattern)].map((m) => {
        const violation = { rule: rule.name, match: m[0], at: m.index!, text, where, known: [] as Known[] };
        violation.known = KNOWN.filter((entry) => covers(entry, violation));
        return violation;
      }),
    ),
  );
}

/** The rules that flag `text`. */
const rulesIn = (text: string) => [...new Set(lint([{ text, where: [] }]).map((violation) => violation.rule))];

/** Whether `entry` covers a match: the same rule, and the match lies inside the entry's text. */
function covers(entry: Known, { rule, text, at, match }: Omit<Violation, "known">): boolean {
  // An empty text would be found at every place, and the loop below would never end.
  if (entry.rule !== rule || !entry.text) return false;
  for (let from = text.indexOf(entry.text); from >= 0; from = text.indexOf(entry.text, from + 1)) {
    if (from <= at && at + match.length <= from + entry.text.length) return true;
  }
  return false;
}

/** The text around a violation, on one line. */
function around(violation: Violation, characters = 40): string {
  const start = Math.max(0, violation.at - characters);
  const end = Math.min(violation.text.length, violation.at + violation.match.length + characters);
  const body = violation.text.slice(start, end).replace(/\s+/g, " ");
  return `${start > 0 ? "…" : ""}${body}${end < violation.text.length ? "…" : ""}`;
}

const named = (entry: Known) => `${entry.rule} in “${entry.text}” (${entry.source}; owner: ${entry.step})`;

/**
 * The violations, grouped by their KNOWN entry (new ones by the text around them), with the places
 * they were sent from: all of them, or the first few. New ones come first, then KNOWN's order.
 */
function report(violations: readonly Violation[], allPlaces: boolean): string[] {
  const groups = new Map<string, { order: number; head: string; places: string[] }>();
  for (const violation of violations) {
    const entry = violation.known[0];
    const key = entry ? `known ${KNOWN.indexOf(entry)}` : `new ${violation.rule} ${around(violation)}`;
    let group = groups.get(key);
    if (!group) {
      const reason = RULES.find((rule) => rule.name === violation.rule)!.reason;
      const head = entry ? named(entry) : `NEW ${violation.rule} (${reason}): ${around(violation)}`;
      groups.set(key, (group = { order: entry ? KNOWN.indexOf(entry) : -1, head, places: [] }));
    }
    for (const place of violation.where) if (!group.places.includes(place)) group.places.push(place);
  }
  return [...groups.values()]
    .sort((a, b) => a.order - b.order)
    .map(({ head, places }) => {
      const shown = allPlaces ? places : places.slice(0, 3);
      const more = places.length > shown.length ? [`… and ${places.length - shown.length} more`] : [];
      return [`${head}, sent from:`, ...[...shown, ...more].map((place) => `    ${place}`)].join("\n");
    });
}

/** Texts that each rule flags, and that no other rule flags. */
const FLAGGED: Record<RuleName, string[]> = {
  "think-tag": ["before closing </think>, then answer", "(Inside <think>, think briefly.)", "<THINKING>"],
  "template-token": ["<|im_start|>assistant", "<|eot_id|>", "<start_of_turn>model", "<end_of_turn>", "<bos>", "a reply</s>", "[INST] Hi [/INST]", "<BOS>", "<START_OF_TURN>"],
  "mask-placeholder": ["took <n> ms", "host=<ip>", "request=<id>", "code=<hex>", "<s> after", "Reply with <ID>", "took <N> ms"],
  "sample-citation": ["citing lines like (filename L123)", "(filename L10-L20)", "Cite lines like (L123)", "(report.csv L5-9)"],
  "line-placeholder": ["with (filename Lnnn) citations", "Cite LNNN."],
  "ellipsis-object": ['"arguments": {...}}', "{ … }"],
  "angle-placeholder": ["NEWS: <topic>", '"quote": "<exact words from line 123>"', "<Value>"],
};

/** Texts that no rule flags: formats a model must see, real line numbers, and words close to the rules. */
const ALLOWED = [
  'Only call a tool when needed, using valid JSON: <tool_call>{"name": "read_document", "arguments": {"document_id": "log"}}</tool_call>',
  "You may emit multiple <tool_call> blocks if needed, otherwise answer directly in plain text.",
  '<tool_response name="read_document">\n{"lines": "1-2"}\n</tool_response>',
  "Document: handbook.md, lines 30-54, under heading on L21:\n<part>\n21| ## Section 2\n</part>",
  "<notes>\n### Lines 1-16\nA note.\n</notes>",
  "  [ERROR x20 L11] ERROR db pool exhausted after 3011 ms",
  "Outline (12/21):\n  L1 Operations handbook\n  L3   Section 1: procedure 1",
  "Think step by step, then answer.",
  "Use `return ...` or an expression, plus optional `console.log(...)`.",
  "if a < b and c > d",
];

/** Places the matrix must reach (see test/helpers/prompt-texts.ts). */
const REACHED = [
  ...["en", "he", "ar", "ru", "fr"].map((language) => `askWithHarness › no files (${language}) › request 1 › system`),
  ...["large log with errors, card", "Markdown file, card", "plain text file, inline"].map(
    (file) => `askWithHarness › ${file} (he) › request 1 › message 1 (user) part 1`,
  ),
  // A table file: the table skill's form first, then the loop's first request.
  ...["small CSV, inline", "large CSV, card"].flatMap((file) => [
    `askWithHarness › ${file} (he) › request 1 (form) › message 1 (user)`,
    `askWithHarness › ${file} (he) › request 2 › message 1 (user) part 1`,
  ]),
  "askWithHarness › table skill: filled › request 1 (form) › system",
  "askWithHarness › table skill: filled › request 2 › system",
  "askWithHarness › table skill: asked again › request 2 (form) › message 3 (user)",
  "askWithHarness › table skill: other refusals › request 2 (form) › message 3 (user)",
  "askWithHarness › table skill: a follow-up about several tables › request 1 (form) › message 1 (user)",
  "skill table-number › body",
  "askWithHarness › large log, raw text (bypassHarness) › request 1 › message 1 (user) part 1",
  "askWithHarness › whole-file read: items › generateText 1 › prompt",
  "askWithHarness › whole-file read: Markdown under headings › generateText 2 › prompt",
  "loop note › final answer",
  "loop note › empty reply",
  "loop note › malformed call",
  "loop note › no answer text",
  "askWithHarness › web search and fetch › generateText 1 › prompt",
  "askWithHarness › web search and fetch › request 1 › tool web_search › description",
  "askWithHarness › web fetch only › request 1 › tool web_fetch › description",
  "askWithHarness › sandbox and a custom tool, no files › request 1 › tool run_js_sandbox › code › description",
  "askWithHarness › sandbox and a custom tool, no files › request 1 › tool word_count › input › description",
  "askWithHarness › web tools beside a log card › request 1 › system",
  "askWithHarness › sandbox beside a log card › request 1 › system",
  ...["thinking model", "model without thinking"].flatMap((model) => [
    `WebLLM (${model}) › tools in the prompt › tools › message 1 (system)`,
    `WebLLM (${model}) › tools in the prompt › toolChoice none, after a tool round › message 4 (user)`,
    `WebLLM (${model}) › native tools › tools › tool read_document › description`,
    `WebLLM (${model}) › native tools › toolChoice none, after a tool round › message 5 (user)`,
    `WebLLM (${model}) › generateText › message 2 (user)`,
    // Requests with thinking off, as the loop sends answer steps, nudges and tight requests.
    `WebLLM (${model}) › tools in the prompt › no tools, thinking off › message 1 (system)`,
    `WebLLM (${model}) › tools in the prompt › no tools, thinking off › message 2 (user)`,
    `WebLLM (${model}) › tools in the prompt › toolChoice none, after a tool round, thinking off › message 4 (user)`,
    `WebLLM (${model}) › native tools › toolChoice none, after a tool round, thinking off › message 5 (user)`,
  ]),
  "OpenAI › tools › tool read_document › description",
  "OpenAI › toolChoice none, after a tool round › message 1 (system)",
  "OpenAI › generateText › message 2 (user)",
];

describe("prompt lint", () => {
  let texts: SentText[] = [];
  let violations: Violation[] = [];
  /** The violations that no KNOWN entry covers. */
  let fresh: Violation[] = [];
  /** The KNOWN entries that cover no violation. */
  let gone: Known[] = [];

  beforeAll(async () => {
    texts = await collectSentTexts();
    violations = lint(texts);
    fresh = violations.filter((violation) => violation.known.length === 0);
    gone = KNOWN.filter((entry) => !violations.some((violation) => violation.known.includes(entry)));
    const withViolations = new Set(violations.map((violation) => violation.text)).size;
    console.log(
      [
        `Prompt lint: ${violations.length} violations in ${withViolations} of the ${texts.length} texts sent to models; ` +
          `${fresh.length} not in KNOWN; ${gone.length} KNOWN entries no longer occur.`,
        ...report(violations, false),
        ...gone.map((entry) => `GONE ${named(entry)}: remove it from KNOWN`),
      ].join("\n"),
    );
  });

  it("each rule flags its own samples, and no other rule flags them", () => {
    for (const rule of RULES) {
      for (const sample of FLAGGED[rule.name]) expect(rulesIn(sample), sample).toEqual([rule.name]);
    }
  });

  it("lets through the formats a model must see", () => {
    for (const text of ALLOWED) expect(rulesIn(text), text).toEqual([]);
  });

  it("reaches every setup of the matrix", () => {
    const places = new Set(texts.flatMap((text) => text.where));
    expect(REACHED.filter((place) => !places.has(place))).toEqual([]);
    // A whole-file read sends three system texts: for the notes on each part, for merging them, and for the answer.
    const system = /^askWithHarness › whole-file read: notes, merged › generateText \d+ › system$/;
    expect(texts.filter(({ where }) => where.some((place) => system.test(place)))).toHaveLength(3);
  });

  // A small model copies a <placeholder> or a {…} of a format: a form and a skill's body have none at all.
  it("finds no angle bracket and no brace in a form or a skill's body", () => {
    const formTexts = texts.filter(({ where }) => where.some((place) => place.includes(" (form) › ") || place.startsWith("skill ")));
    expect(formTexts.length).toBeGreaterThanOrEqual(10);
    expect(formTexts.filter(({ text }) => /[<>{}]/.test(text)).map(({ text }) => text)).toEqual([]);
  });

  it("finds no violation that is not in KNOWN", () => {
    expect(report(fresh, true), "Remove these from the prompts, or add them to KNOWN with the step that removes them").toEqual([]);
  });

  it("finds every KNOWN entry still in a prompt", () => {
    expect(gone.map(named), "These no longer occur: remove them from KNOWN").toEqual([]);
  });

  it("covers each violation by one KNOWN entry at most", () => {
    const twice = violations.filter((violation) => violation.known.length > 1);
    expect([...new Set(twice.map((violation) => `${around(violation)}: ${violation.known.map(named).join("; ")}`))]).toEqual([]);
  });

  it("gives each KNOWN entry a text, a source and the step that removes it", () => {
    const incomplete = KNOWN.filter(
      (entry) => !entry.text.trim() || !/^src\/\S+\.ts:\d/.test(entry.source) || !/^(?:step \d|none \(.+\))$/.test(entry.step),
    );
    expect(incomplete).toEqual([]);
  });
});
