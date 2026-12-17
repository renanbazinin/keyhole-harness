// Roadmap step 2, evidence first: the table skill's form. For a question about a table the harness
// asks the model a short form, checks each answer against the real columns and values, asks once
// more after a bad one, and otherwise skips; then it runs aggregate_table itself, as turn 1.
import { describe, expect, it } from "vitest";
import { estimateMessageTokens, estimateSystemTokens, REPLY_TOKENS } from "../src/core/harness.js";
import {
  askWithHarness,
  BUILTIN_SKILLS,
  FORM_SYSTEM,
  formOutputTokens,
  ingestDocument,
  MemoryDocumentStore,
  parseSkill,
  requestTokensFor,
  TABLE_NUMBER_SKILL,
  type AskOptions,
  type AskResult,
  type HarnessEvent,
  type ModelCapabilities,
  type ModelRequest,
  type ModelToolRound,
  type StoredDocument,
  type ToolResult,
} from "../src/index.js";
import { fakeBehaviors, fakeModel, scriptedModel, type FakePlan, type ScriptedStep } from "../src/testing/index.js";

const WINDOW = 4_096;
const CAPABILITIES: ModelCapabilities = { contextTokens: WINDOW, supportsTools: true, switchesThinkingOff: true };

/** Orders like a sales export: 4 regions, 4 quarters, 4 products at fixed prices, 3 channels. */
function salesCsv(rows = 320): string {
  const regions = ["North America", "Europe", "APAC", "LATAM"];
  const quarters = ["Q1", "Q2", "Q3", "Q4"];
  const products = [
    ["EdgeGateway", 420],
    ["VectorCache", 290],
    ["HarnessPro", 650],
    ["StreamCore", 180],
  ] as const;
  const channels = ["Direct", "Partner", "Self-Serve"];
  const lines = ["order_id,region,quarter,product,units,revenue,channel"];
  for (let i = 0; i < rows; i++) {
    const [product, price] = products[(i * 7 + Math.floor(i / 4)) % 4]!;
    const units = 1 + ((i * 13) % 17);
    lines.push(`${10_001 + i},${regions[i % 4]},${quarters[Math.floor(i / 80) % 4]},${product},${units},${units * price},${channels[i % 3]}`);
  }
  return lines.join("\n");
}
const SALES = salesCsv();
const salesRows = SALES.split("\n").slice(1).map((line) => line.split(","));
const EUROPE_REVENUE = salesRows.filter((cells) => cells[1] === "Europe").reduce((sum, cells) => sum + Number(cells[5]), 0);
const HARNESS_PRO_ORDERS = salesRows.filter((cells) => cells[3] === "HarnessPro").length;

/** A bank statement laid out from a spreadsheet, in Hebrew: a title, the table, a total and a note. */
const STATEMENT = [
  "פירוט תנועות בחשבון 12-345-678",
  "תקופה: 01/01/26 - 31/03/26",
  "",
  "| תאריך | תיאור | חובה | זכות | יתרה |",
  "| --- | --- | --- | --- | --- |",
  "| 2026-01-01 | משכורת |  | 12500 | 15000 |",
  "| 2026-01-05 | שכר דירה | 5200 |  | 9800 |",
  "| 2026-01-10 | סופר | 430.5 |  | 9369.5 |",
  "",
  'סה"כ · חובה: 5630.5 · זכות: 12500',
  "* הנתונים אינם מהווים אישור רשמי",
].join("\n");

/** Charges by card, as a spreadsheet's sections. The card ending 9012 was charged 1,273.9. */
const CARDS = [
  "Section,Date,Merchant,Amount",
  "Card ending 1234,2026-01-03,Coffee Corner,12.5",
  "Card ending 1234,2026-01-09,Book Barn,48",
  "Card ending 5678,2026-01-04,Fuel Stop,210.4",
  "Card ending 5678,2026-01-15,Grocer,96.3",
  "Card ending 9012,2026-01-07,Airline,1250",
  "Card ending 9012,2026-01-21,Taxi,23.9",
].join("\n");

/** Costs by month: a second CSV, for questions about several tables. */
const COSTS = ["month,team,cost", "Jan,alpha,1200", "Feb,alpha,900", "Jan,beta,400", "Feb,beta,650"].join("\n");

/** A Markdown file of two tables. */
const TWO_TABLES = [
  "# Two tables",
  "| team | tickets |",
  "| --- | --- |",
  "| alpha | 12 |",
  "| beta | 7 |",
  "",
  "| service | port |",
  "| --- | --- |",
  "| api | 8080 |",
  "| db | 5432 |",
].join("\n");

const FILES = {
  sales: { name: "sales.csv", text: SALES },
  statement: { name: "statement.xlsx", text: STATEMENT, format: "markdown" as const },
  cards: { name: "cards.csv", text: CARDS },
  costs: { name: "costs.csv", text: COSTS },
  two: { name: "two.md", text: TWO_TABLES },
};
type FileKey = keyof typeof FILES;

async function storeWith(...keys: FileKey[]): Promise<MemoryDocumentStore> {
  const store = new MemoryDocumentStore();
  for (const key of keys) await store.put(await ingestDocument({ id: key, ...FILES[key] }));
  return store;
}

const user = (text: string) => [{ role: "user" as const, text }];
const lines = (...items: string[]) => items.join("\n");
const SUM_EUROPE = lines("operation: sum", "column: revenue", "filters: Europe", "group: none");
const EUROPE_QUESTION = "What is the total revenue for the Europe region?";
/** The form's last line, and the last lines of a second ask's note. */
const CLOSING =
  "Reply with a line for each field: operation, column, filters and group. Write each as the field's name, a colon and your answer. For filters, write a line for each answer, up to 3.";
const AGAIN = lines(
  "If no choice fits the question, write operation: none.",
  "Reply again with a line for each field: operation, column, filters and group. For filters, write a line for each answer, up to 3.",
);

/** One question with a scripted model in a 4,096-token window. */
async function ask(
  script: readonly ScriptedStep[],
  keys: FileKey[],
  question: string | AskOptions["messages"],
  more: Partial<AskOptions> = {},
  capabilities: ModelCapabilities = CAPABILITIES,
) {
  const scripted = scriptedModel(script, { capabilities });
  const result = await askWithHarness({
    store: await storeWith(...keys),
    model: scripted.model,
    documentIds: keys,
    messages: typeof question === "string" ? user(question) : question,
    ...more,
  });
  expect(scripted.left()).toBe(0);
  return { result, requests: scripted.requests.map((record) => record.request), records: scripted.requests };
}

const formText = (request: ModelRequest): string => {
  const first = request.messages[0];
  return first && first.role !== "tools" ? first.parts.map((part) => part.text).join("\n") : "";
};

/** A request in scaled tokens (scale 1), as the loop counts its own. */
const tokensOf = (request: ModelRequest): number =>
  estimateSystemTokens(request.system) + REPLY_TOKENS + request.messages.reduce((sum, message) => sum + estimateMessageTokens(message), 0);

const toolRounds = (request: ModelRequest): ModelToolRound[] =>
  request.messages.filter((message): message is ModelToolRound => message.role === "tools");

const skillEvents = (result: AskResult) => result.events.filter((event): event is Extract<HarnessEvent, { type: "skill_run" }> => event.type === "skill_run");

describe("the table skill's form", () => {
  it("is filled in at once: the harness makes the call as turn 1, after the question, and adds the skill's body", async () => {
    const { result, requests, records } = await ask([{ text: SUM_EUROPE }, { text: "Europe made 1 in revenue." }], ["sales"], EUROPE_QUESTION);
    expect(requests).toHaveLength(2);
    expect(requests[0]!.purpose).toBe("form");
    expect(formText(requests[0]!)).toBe(
      lines(
        "Fill in this form for the question below, about the table in sales.csv. Pick each answer from its list, or write none. group gives one result for each value of its column.",
        "",
        "operation: sum; count; average; min; max; none",
        "column: 1 order_id; 2 region; 3 quarter; 4 product; 5 units; 6 revenue; 7 channel; none",
        "filters: up to 3 lines, each one value from these lists, or none",
        "  region: North America; Europe; APAC; LATAM",
        "  quarter: Q1; Q2; Q3; Q4",
        "  product: EdgeGateway; StreamCore; HarnessPro; VectorCache",
        "  channel: Direct; Partner; Self-Serve",
        "group: 2 region; 3 quarter; 4 product; 7 channel; none",
        "",
        `Question: """${EUROPE_QUESTION}"""`,
        "",
        CLOSING,
      ),
    );
    const call = {
      id: "skill_1",
      name: "aggregate_table",
      args: { document_id: "sales", metrics: ["sum:revenue"], filters: [{ column: "region", op: "=", value: "Europe" }] },
    };
    expect(result.skills).toEqual([
      {
        skill: "table-number",
        picks: { operation: "sum", column: "revenue", filters: ["Europe"], group: "none" },
        asks: 1,
        outcome: "ran",
        misses: [],
        call,
      },
    ]);
    expect(skillEvents(result)).toEqual([{ type: "skill_run", timestamp: expect.any(Number), ...result.skills![0]! }]);
    // The loop's first request holds the call's round after the question, and the body in its system text.
    const loop = requests[1]!;
    expect(records[1]!.keys).not.toContain("purpose");
    expect(loop.messages.at(-2)).toMatchObject({ role: "user" });
    const round = loop.messages.at(-1) as ModelToolRound;
    expect(round.calls).toMatchObject([call]);
    expect((round.answers[0]!.result.groups as Array<{ values: Record<string, number> }>)[0]!.values["sum:revenue"]).toBe(EUROPE_REVENUE);
    expect(loop.system.endsWith(`\n\n${BUILTIN_SKILLS[0]!.body}`)).toBe(true);
    expect(result.steps.map((step) => step.id)).toEqual(["skill_1"]);
    expect(result.usage.requests).toBe(2);
  });

  it("asks once more after a bad answer, offering the values that contain it first", async () => {
    const question = "What is the total amount charged on the card ending 9012?";
    const first = lines("operation: sum", "column: Amount", "filters: 9012", "group: none");
    const second = lines("operation: sum", "column: Amount", "filters: Card ending 9012", "group: none");
    const { result, requests } = await ask([{ text: first }, { text: second }, { text: "1273.9" }], ["cards"], question);
    expect(requests.map((request) => request.purpose)).toEqual(["form", "form", undefined]);
    const again = requests[1]!;
    expect(again.messages).toHaveLength(3);
    expect(again.messages[0]).toEqual(requests[0]!.messages[0]);
    expect(again.messages[1]).toEqual({ role: "assistant", parts: [{ text: first }] });
    expect(again.messages[2]).toEqual({
      role: "user",
      parts: [
        {
          text: lines(
            "These answers do not fit the form:",
            '- filters: "9012" is not a value in cards.csv. Choose from: Card ending 9012; Card ending 1234; Card ending 5678; 2026-01-03; 2026-01-09; 2026-01-04; 2026-01-15; 2026-01-07.',
            AGAIN,
          ),
        },
      ],
    });
    expect(result.skills).toEqual([
      {
        skill: "table-number",
        picks: { operation: "sum", column: "Amount", filters: ["Card ending 9012"], group: "none" },
        asks: 2,
        outcome: "ran",
        misses: [
          {
            ask: 1,
            field: "filters",
            value: "9012",
            reason: "is not a value in cards.csv",
            choices: ["Card ending 9012", "Card ending 1234", "Card ending 5678", "2026-01-03", "2026-01-09", "2026-01-04", "2026-01-15", "2026-01-07"],
          },
        ],
        call: {
          id: "skill_1",
          name: "aggregate_table",
          args: { document_id: "cards", metrics: ["sum:Amount"], filters: [{ column: "Section", op: "=", value: "Card ending 9012" }] },
        },
      },
    ]);
    expect(result.usage.requests).toBe(3);
  });

  it("gives up after a second miss: no call, and exactly the requests of a question without skills", async () => {
    const bad = lines("operation: total", "column: revenue", "filters: Europe");
    const answer: ScriptedStep[] = [{ text: "", calls: [{ id: "a1", name: "aggregate_table", args: { document_id: "sales" } }] }, { text: "Done." }];
    const without = await ask(answer, ["sales"], EUROPE_QUESTION, { skills: false });
    const missed = await ask([{ text: bad }, { text: bad }, ...answer], ["sales"], EUROPE_QUESTION);
    expect(missed.requests.slice(0, 2).map((request) => request.purpose)).toEqual(["form", "form"]);
    expect(missed.requests.slice(2)).toEqual(without.requests);
    expect(missed.records.slice(2).map((record) => record.keys)).toEqual(without.records.map((record) => record.keys));
    expect(missed.result.text).toBe(without.result.text);
    expect(missed.result.steps.map((step) => step.id)).toEqual(["a1"]);
    expect(missed.result.skills).toEqual([
      {
        skill: "table-number",
        picks: { operation: "total", column: "revenue", filters: ["Europe"] },
        asks: 2,
        outcome: "skipped",
        misses: [1, 2].map((at) => ({
          ask: at,
          field: "operation",
          value: "total",
          reason: "is not a choice",
          choices: ["sum", "count", "average", "min", "max", "none"],
        })),
        reason: "missed twice",
      },
    ]);
    expect(without.result.skills).toBeUndefined();
    expect(without.result.events.some((event) => event.type === "skill_run")).toBe(false);
  });

  it("makes no call for operation none, and counts it as no miss", async () => {
    const without = await ask([{ text: "Hello." }], ["sales"], "Hi there", { skills: false });
    const none = await ask([{ text: lines("operation: none", "column: no such column") }, { text: "Hello." }], ["sales"], "Hi there");
    expect(none.requests.slice(1)).toEqual(without.requests);
    expect(none.result.skills).toEqual([
      { skill: "table-number", picks: { operation: "none", column: "no such column" }, asks: 1, outcome: "none", misses: [] },
    ]);
  });

  it("skips an unreadable reply at once, a reply cut off before its last field, and an error", async () => {
    const unreadable = await ask([{ text: "I would add up the revenue of Europe." }, { text: "Done." }], ["sales"], EUROPE_QUESTION);
    expect(unreadable.result.skills).toMatchObject([{ asks: 1, outcome: "skipped", reason: "unreadable", misses: [] }]);
    expect(unreadable.requests[1]!.purpose).toBeUndefined();

    // The cut reply's last line may be half a line: without it, filters and group have none.
    const cut = await ask([{ text: lines("operation: sum", "column: revenue", "filters: Eur"), finish: "cut" }, { text: "Done." }], ["sales"], EUROPE_QUESTION);
    expect(cut.result.skills).toMatchObject([{ asks: 1, outcome: "skipped", reason: "cut off" }]);
    // Cut off after every field had its line: the answers count.
    const whole = await ask(
      [{ text: `${SUM_EUROPE}\nThe revenue of Europe is what`, finishReason: "length" }, { text: "Done." }],
      ["sales"],
      EUROPE_QUESTION,
    );
    expect(whole.result.skills).toMatchObject([{ asks: 1, outcome: "ran" }]);

    const failing = await ask([{ throw: new Error("Upstream overloaded") }, { text: "Done." }], ["sales"], EUROPE_QUESTION);
    expect(failing.result.skills).toMatchObject([{ asks: 1, outcome: "skipped", reason: "error", error: "Upstream overloaded" }]);
    expect(failing.result.answered).toBe(true);
  });

  it("throws an abort, from the form's request or after it", async () => {
    for (const throws of [true, false]) {
      const controller = new AbortController();
      const reason = new Error("stopped");
      const { model } = scriptedModel(
        [
          () => {
            controller.abort(reason);
            return throws ? { throw: new DOMException("Aborted", "AbortError") } : { text: SUM_EUROPE };
          },
        ],
        { capabilities: CAPABILITIES },
      );
      const asked = askWithHarness({
        store: await storeWith("sales"),
        model,
        documentIds: ["sales"],
        messages: user(EUROPE_QUESTION),
        signal: controller.signal,
      });
      await expect(asked).rejects.toBe(reason);
    }
  });

  it("is one request with temperature 0, thinking off, no tools and purpose form, that fits the window", async () => {
    const { records } = await ask([{ text: SUM_EUROPE }, { text: "Done." }], ["sales"], EUROPE_QUESTION);
    const form = records[0]!;
    expect(form.keys).toEqual(["system", "messages", "maxOutputTokens", "temperature", "thinking", "purpose"]);
    expect(form.request).toMatchObject({ system: FORM_SYSTEM, maxOutputTokens: 160, temperature: 0, thinking: "off", purpose: "form" });
    expect(form.request.messages).toHaveLength(1);
    expect(tokensOf(form.request)).toBeLessThanOrEqual(requestTokensFor(WINDOW));

    // An adapter that cannot switch thinking off leaves room to think: 600 tokens, or an eighth of the window.
    const thinking = await ask([{ text: SUM_EUROPE }, { text: "Done." }], ["sales"], EUROPE_QUESTION, {}, { ...CAPABILITIES, switchesThinkingOff: false });
    expect(thinking.requests[0]!.maxOutputTokens).toBe(512);
    expect(formOutputTokens({ id: "m", capabilities: { switchesThinkingOff: false }, send: async () => ({ text: "", calls: [] }) }, 32_768)).toBe(600);
  });

  it("cuts long lists to fit a small window, keeping the values the question names, and the second ask fits too", async () => {
    // Twelve text columns of 50 values each, all listed in the profile, and a number column.
    const header = [...Array.from({ length: 12 }, (_, at) => `category_${at + 1}`), "amount"];
    const rows = Array.from({ length: 50 }, (_, row) => [...header.slice(0, -1).map((_, at) => `item ${row + 1} of group ${at + 1} long`), String(row + 1)]);
    const wide = [header.join(","), ...rows.map((cells) => cells.join(","))].join("\n");
    const store = new MemoryDocumentStore();
    await store.put(await ingestDocument({ id: "wide", name: "wide.csv", text: wide }));
    const window = 2_048;
    const { model, requests } = scriptedModel(
      [
        { text: lines("operation: sum", "column: amount", "filters: item 37") },
        { text: lines("operation: sum", "column: amount", "filters: item 37 of group 2 long") },
        { text: "Done." },
      ],
      { capabilities: { contextTokens: window, supportsTools: true, switchesThinkingOff: true } },
    );
    const question = "What is the total amount for item 37 of group 2 long?";
    const result = await askWithHarness({ store, model, documentIds: ["wide"], messages: user(question) });
    const text = formText(requests[0]!.request);
    expect(text).toMatch(/\n {2}category_2: item 37 of group 2 long; item 1 of group 2 long; .*; …\n/);
    expect(text).toMatch(/\n {2}category_1: item 1 of group 1 long; .*; …\n/);
    expect(tokensOf(requests[0]!.request)).toBeLessThanOrEqual(Math.min(window / 2, requestTokensFor(window) - 160 - 200));
    expect(tokensOf(requests[1]!.request)).toBeLessThanOrEqual(requestTokensFor(window));
    expect(result.skills).toMatchObject([
      {
        asks: 2,
        outcome: "ran",
        misses: [{ ask: 1, field: "filters", value: "item 37", choices: expect.arrayContaining(["item 37 of group 1 long", "item 37 of group 2 long"]) }],
        call: { args: { filters: [{ column: "category_2", op: "=", value: "item 37 of group 2 long" }] } },
      },
    ]);
  });

  it("quotes the earlier question and answer of a follow-up", async () => {
    const messages: AskOptions["messages"] = [
      { role: "user", text: EUROPE_QUESTION },
      { role: "assistant", text: `<think>Add it up.</think>The total revenue for Europe is ${EUROPE_REVENUE}.` },
      { role: "user", text: "And for APAC?" },
    ];
    const { requests, result } = await ask([{ text: lines("operation: sum", "column: revenue", "filters: APAC") }, { text: "Done." }], ["sales"], messages);
    expect(formText(requests[0]!)).toContain(
      lines(
        `Earlier question: ${EUROPE_QUESTION}`,
        `Earlier answer: The total revenue for Europe is ${EUROPE_REVENUE}.`,
        'Question: """And for APAC?"""',
      ),
    );
    expect(result.skills?.[0]?.call?.args).toMatchObject({ filters: [{ column: "region", value: "APAC" }] });
    // Each is cut to about 300 characters.
    const long = await ask([{ text: "operation: none" }, { text: "Done." }], ["sales"], [
      { role: "user", text: `Tell me ${"about the regions ".repeat(40)}` },
      { role: "assistant", text: "Sure. ".repeat(100) },
      { role: "user", text: "Now the total?" },
    ]);
    const earlier = formText(long.requests[0]!).split("\n").filter((line) => line.startsWith("Earlier "));
    expect(earlier).toHaveLength(2);
    for (const line of earlier) expect(line.length).toBeLessThanOrEqual(320);
  });

  it("asks which table when the files have several, and reads the table from the column when the answer leaves it out", async () => {
    const question = "What did the alpha team cost in total?";
    const picked = await ask([{ text: lines("table: 2", "operation: sum", "column: cost", "filters: alpha", "group: none") }, { text: "Done." }], ["sales", "costs"], question);
    const text = formText(picked.requests[0]!);
    expect(text).toContain("table: 1 sales.csv; 2 costs.csv; none\n");
    expect(text).toContain("  table 2, team: alpha; beta\n");
    expect(text).toContain("Reply with a line for each field: table, operation, column, filters and group.");
    expect(picked.result.skills?.[0]).toMatchObject({
      outcome: "ran",
      picks: { table: "2", operation: "sum", column: "cost", filters: ["alpha"], group: "none" },
      call: { args: { document_id: "costs", metrics: ["sum:cost"], filters: [{ column: "team", op: "=", value: "alpha" }] } },
    });

    // No table line: only costs.csv has a column "cost".
    const inferred = await ask([{ text: lines("operation: sum", "column: cost", "filters: alpha") }, { text: "Done." }], ["sales", "costs"], question);
    expect(inferred.result.skills?.[0]).toMatchObject({ outcome: "ran", call: { args: { document_id: "costs" } } });

    // A file of two tables: the call names the table.
    const two = await ask(
      [{ text: lines("table: two.md table 2", "operation: count", "filters: api") }, { text: "Done." }],
      ["two"],
      "How many services use port 8080?",
    );
    expect(formText(two.requests[0]!)).toContain("table: 1 two.md table 1; 2 two.md table 2; none\n");
    expect(two.result.skills?.[0]?.call?.args).toEqual({
      document_id: "two",
      table: "2",
      metrics: ["count"],
      filters: [{ column: "service", op: "=", value: "api" }],
    });
  });

  it("works with a Hebrew column and Hebrew values", async () => {
    const question = "מה הסכום הכולל בעמודת חובה?";
    const debit = await ask([{ text: lines("operation: sum", "column: חובה", "filters: none", "group: none") }, { text: "5630.5" }], ["statement"], question);
    expect(formText(debit.requests[0]!)).toContain("column: 1 תאריך; 2 תיאור; 3 חובה; 4 זכות; 5 יתרה; none\n");
    expect(debit.result.skills?.[0]?.call?.args).toEqual({ document_id: "statement", metrics: ["sum:חובה"] });
    const round = toolRounds(debit.requests[1]!)[0]!;
    expect((round.answers[0]!.result.groups as Array<{ values: Record<string, number> }>)[0]!.values["sum:חובה"]).toBe(5630.5);

    // A value with its letters and spaces written otherwise: by its column, and with an extra space.
    const rent = await ask([{ text: lines("operation: sum", "column: 3", "filters: תיאור = שכר  דירה") }, { text: "5200" }], ["statement"], "כמה שילמתי על שכר דירה?");
    expect(rent.result.skills?.[0]?.call?.args).toEqual({
      document_id: "statement",
      metrics: ["sum:חובה"],
      filters: [{ column: "תיאור", op: "=", value: "שכר דירה" }],
    });
  });

  it("names both columns of a value that is in two, and refuses a column that is not a number for a sum", async () => {
    const store = new MemoryDocumentStore();
    await store.put(await ingestDocument({ id: "t", name: "teams.csv", text: "lead,owner,hours\nalpha,beta,3\nbeta,gamma,4" }));
    const { model, requests } = scriptedModel(
      [{ text: lines("operation: sum", "column: owner", "filters: beta") }, { text: lines("operation: sum", "column: hours", "filters: lead = beta") }, { text: "Done." }],
      { capabilities: CAPABILITIES },
    );
    const result = await askWithHarness({ store, model, documentIds: ["t"], messages: user("Hours of beta?") });
    expect(formText({ ...requests[1]!.request, messages: [requests[1]!.request.messages[2]!] })).toBe(
      lines(
        "These answers do not fit the form:",
        '- column: "owner" is not a number column. Choose from: hours.',
        '- filters: "beta" is in 2 columns: lead and owner. Choose from: lead = beta; owner = beta.',
        AGAIN,
      ),
    );
    expect(result.skills?.[0]?.call?.args).toEqual({ document_id: "t", metrics: ["sum:hours"], filters: [{ column: "lead", op: "=", value: "beta" }] });
  });

  it("runs only when a file is a table, skills are on, and the loop has a turn for the call", async () => {
    const plain = await ask([{ text: "Done." }], ["sales"], EUROPE_QUESTION, { skills: false });
    expect(plain.requests.every((request) => request.purpose === undefined)).toBe(true);
    const oneTurn = await ask([{ text: "Done." }], ["sales"], EUROPE_QUESTION, { maxTurns: 1 });
    expect(oneTurn.result.skills).toBeUndefined();
    // A skill of the app's own replaces the built-in ones.
    const mine = parseSkill(
      "---\nname: row-count\ndescription: Rows\napplies-to: table\nsteps:\n  - ask: { operation: [count, none], filters: table-values }\n  - tool: aggregate_table\n---\nSay how many rows.",
    );
    const counted = await ask([{ text: lines("operation: count", "filters: Europe") }, { text: "Done." }], ["sales"], "How many Europe orders?", { skills: [mine] });
    expect(formText(counted.requests[0]!)).toContain("operation: count; none\nfilters: up to 3 lines");
    expect(counted.result.skills).toMatchObject([{ skill: "row-count", outcome: "ran", call: { args: { metrics: ["count"] } } }]);
    expect(counted.requests[1]!.system.endsWith("\n\nSay how many rows.")).toBe(true);
  });
});

/** One question about `text` (a CSV, unless named .md) with a scripted model: its form's replies, then "Done.". */
async function askAbout(name: string, text: string, question: string, replies: readonly string[], more: Partial<AskOptions> = {}) {
  const store = new MemoryDocumentStore();
  await store.put(await ingestDocument({ id: "t", name, text }));
  const scripted = scriptedModel([...replies.map((reply) => ({ text: reply })), { text: "Done." }], { capabilities: CAPABILITIES });
  const result = await askWithHarness({ store, model: scripted.model, documentIds: ["t"], messages: user(question), ...more });
  expect(scripted.left()).toBe(0);
  const requests = scripted.requests.map((record) => record.request);
  const round = requests.flatMap(toolRounds).find((each) => each.calls[0]?.id === "skill_1");
  return { result, requests, run: result.skills?.[0], groups: round?.answers[0]?.result.groups as Array<{ key: Record<string, string>; count: number; values: Record<string, number | string> }> | undefined };
}

/** The note of a second ask. */
const noteOf = (request: ModelRequest | undefined): string => {
  const note = request?.messages[2];
  return note && note.role !== "tools" ? note.parts.map((part) => part.text).join("\n") : "";
};

describe("a reply as a small model writes it", () => {
  const europe = { document_id: "sales", metrics: ["sum:revenue"], filters: [{ column: "region", op: "=", value: "Europe" }] };
  const FORM_LINES = [
    "operation: sum; count; average; min; max; none",
    "column: 1 order_id; 2 region; 3 quarter; 4 product; 5 units; 6 revenue; 7 channel; none",
    "filters: up to 3 lines, each one value from these lists, or none",
    "  region: North America; Europe; APAC; LATAM",
    "  quarter: Q1; Q2; Q3; Q4",
    "group: 2 region; 3 quarter; 4 product; 7 channel; none",
  ];
  const layouts: Record<string, string> = {
    "filter by": lines("operation: sum", "column: revenue", "filter by: Europe", "group: none"),
    "a numbered filter label": lines("operation: sum", "column: revenue", "filter 1: Europe", "group: none"),
    "a column's line under an empty filters line": lines("operation: sum", "column: revenue", "filters:", "  region: Europe", "group: none"),
    "a list under an empty filters line": lines("operation: sum", "column: revenue", "filters:", "- Europe", "group: none"),
    "a column's name as the label": lines("operation: sum", "column: revenue", "region: Europe", "group: none"),
    "bold lines": lines("**operation: sum**", "- **column: revenue**", "*filters: Europe*", "`group: none`"),
    "= for the colon": lines("Operation = Sum", "Column = revenue", "Filters = Europe", "Group = none"),
    JSON: '{"operation": "sum", "column": "revenue", "filters": ["Europe"], "group": "none"}',
    "a sentence copied before the first line": lines("Reply with the form's lines only. operation: sum", "column: revenue", "filters: Europe", "group: none"),
    "the form copied first": lines(...FORM_LINES, "", SUM_EUROPE),
    "draft lines in its thinking": lines("<think>", "filters: Q1", "filters: APAC", "</think>", SUM_EUROPE),
    "marks of writing direction": SUM_EUROPE.split("\n").map((line) => `\u200f${line}`).join("\n"),
  };
  for (const [layout, reply] of Object.entries(layouts)) {
    it(`reads ${layout}`, async () => {
      const { run } = await askAbout("sales.csv", SALES, EUROPE_QUESTION, [reply]);
      expect(run).toMatchObject({ outcome: "ran", asks: 1, misses: [] });
      expect(run?.call?.args).toEqual({ ...europe, document_id: "t" });
    });
  }

  it("reads a group under another label, and the last 3 filter lines refuse a 4th", async () => {
    for (const label of ["group by", "group_by", "Group By"]) {
      const { run } = await askAbout("sales.csv", SALES, "What is the revenue of each region?", [lines("operation: sum", "column: revenue", "filters: none", `${label}: region`)]);
      expect(run?.call?.args).toEqual({ document_id: "t", metrics: ["sum:revenue"], group_by: ["region"] });
    }
    const four = await askAbout("sales.csv", SALES, EUROPE_QUESTION, [
      lines("operation: sum", "column: revenue", "filters: Europe", "filters: Q1", "filters: Direct", "filters: HarnessPro"),
      "operation: none",
    ]);
    expect(four.run?.misses).toEqual([{ ask: 1, field: "filters", value: "HarnessPro", reason: "is more than the 3 filters a reply may have" }]);
  });

  it("asks again when the filters are missing and a line of another label holds a value", async () => {
    const { run, requests } = await askAbout("sales.csv", SALES, EUROPE_QUESTION, [
      lines("operation: sum", "column: revenue", "area: Europe"),
      lines("filters: Europe", "group: none"),
    ]);
    expect(noteOf(requests[1])).toContain("- filters: no answer.\n- group: no answer.\n");
    expect(run).toMatchObject({ outcome: "ran", asks: 2, call: { args: { ...europe, document_id: "t" } } });
    // A line of another label that is no value of the table is left out: the filters are none.
    const chatty = await askAbout("sales.csv", SALES, "What is the total revenue?", [lines("operation: sum", "column: revenue", "Note: the question asks for every order.")]);
    expect(chatty.run).toMatchObject({ outcome: "ran", asks: 1, call: { args: { document_id: "t", metrics: ["sum:revenue"] } } });
  });

  it("keeps the first reply's answers when the second fixes only the refused one", async () => {
    const question = "What is the total amount charged on the card ending 9012?";
    const { run, groups } = await askAbout("cards.csv", CARDS, question, [
      lines("operation: sum", "column: Amount", "filters: 9012", "group: none"),
      "filters: Card ending 9012",
    ]);
    expect(run).toMatchObject({
      outcome: "ran",
      asks: 2,
      picks: { operation: "sum", column: "Amount", filters: ["Card ending 9012"], group: "none" },
      call: { args: { metrics: ["sum:Amount"], filters: [{ column: "Section", op: "=", value: "Card ending 9012" }] } },
    });
    expect(groups?.[0]?.values["sum:Amount"]).toBe(1273.9);
  });

  it("refuses a column line copied with several choices, and quotes a refused answer as written", async () => {
    const { run, requests } = await askAbout("sales.csv", SALES, "What is the total revenue?", [
      lines("operation: sum", "column: 1 order_id; 6 revenue", "filters: none", "group: none"),
      lines("operation: sum", "column: revenue", "filters: none", "group: none"),
    ]);
    expect(run?.misses).toMatchObject([{ ask: 1, field: "column", value: "1 order_id; 6 revenue", reason: "is not a column" }]);
    expect(run?.call?.args).toEqual({ document_id: "t", metrics: ["sum:revenue"] });
    expect(noteOf(requests[1])).toContain('- column: "1 order_id; 6 revenue" is not a column.');
    const shops = ["shop,amount", 'שופרסל בע"מ,250', "Café,65"].join("\n");
    const quoted = await askAbout("shops.csv", shops, "כמה שילמתי?", [lines("operation: sum", "column: amount", 'filters: שופרסל בע"מ סניף'), "operation: none"]);
    expect(noteOf(quoted.requests[1])).toContain('- filters: "שופרסל בע"מ סניף" is not a value in shops.csv.');
  });
});

describe("the table skill's check", () => {
  it("makes the calls of each operation: average, min and max, and a group", async () => {
    const calls: Record<string, unknown> = {};
    for (const [operation, column, group] of [
      ["average", "revenue", "region"],
      ["min", "units", "none"],
      ["max", "revenue", "none"],
    ] as const) {
      const { run } = await askAbout("sales.csv", SALES, "Tell me about the revenue.", [lines(`operation: ${operation}`, `column: ${column}`, "filters: none", `group: ${group}`)]);
      calls[operation] = run?.call?.args;
    }
    expect(calls).toEqual({
      average: { document_id: "t", metrics: ["avg:revenue"], group_by: ["region"] },
      min: { document_id: "t", metrics: ["min:units"] },
      max: { document_id: "t", metrics: ["max:revenue"] },
    });
    const many = await askAbout("sales.csv", SALES, "Revenue by order?", [lines("operation: sum", "column: revenue", "filters: none", "group: order_id"), "operation: none"]);
    expect(many.run?.misses).toMatchObject([{ field: "group", value: "order_id", reason: "has too many values to group by" }]);
  });

  it("takes several values: of two columns as two filters, of one column as a group", async () => {
    const both = await askAbout("sales.csv", SALES, "What was the revenue in Europe in Q1?", [lines("operation: sum", "column: revenue", "filters: Europe; Q1")]);
    expect(both.run?.call?.args).toEqual({
      document_id: "t",
      metrics: ["sum:revenue"],
      filters: [
        { column: "region", op: "=", value: "Europe" },
        { column: "quarter", op: "=", value: "Q1" },
      ],
    });
    const comma = await askAbout("sales.csv", SALES, "What was the revenue in Europe in Q1?", [lines("operation: sum", "column: revenue", "filters: Europe, Q1")]);
    expect(comma.run?.call?.args).toEqual(both.run?.call?.args);
    // Q1 and Q2: each quarter's sum, with the other filters kept.
    const quarters = await askAbout("sales.csv", SALES, "What was the revenue of Europe in Q1 and Q2?", [
      lines("operation: sum", "column: revenue", "filters: Q1", "filters: Q2", "filters: Europe"),
    ]);
    expect(quarters.run?.call?.args).toEqual({
      document_id: "t",
      metrics: ["sum:revenue"],
      filters: [{ column: "region", op: "=", value: "Europe" }],
      group_by: ["quarter"],
    });
  });

  it("refuses a filter that is not one value, and reads none words as values only when the question names them", async () => {
    const orders = ["id,status,amount", "1,Open,10", "2,N/A,20", "3,Closed,30", "4,N/A,5", "5,None,7"].join("\n");
    const negation = await askAbout("orders.csv", orders, "What is the total amount of orders that are not open?", [
      lines("operation: sum", "column: amount", "filters: status != Open"),
      "operation: none",
    ]);
    expect(negation.run).toMatchObject({ outcome: "none", misses: [{ field: "filters", value: "status != Open", reason: "is not one value: a filter keeps the rows that have one value" }] });
    expect(noteOf(negation.requests[1])).toContain("\nIf no choice fits the question, write operation: none.\n");
    const named = await askAbout("orders.csv", orders, "How many orders have the status N/A?", [lines("operation: count", "column: none", "filters: N/A")]);
    expect(named.run?.call?.args).toEqual({ document_id: "t", metrics: ["count"], filters: [{ column: "status", op: "=", value: "N/A" }] });
    const none = await askAbout("orders.csv", orders, "How many orders are there?", [lines("operation: count", "column: none", "filters: None")]);
    expect(none.run?.call?.args).toEqual({ document_id: "t", metrics: ["count"] });
  });

  it("counts the rows with a value in the column a count names", async () => {
    const orders = ["id,discount", "1,", "2,10", "3,", "4,5", "5,", "6,", "7,15", "8,"].join("\n");
    const { run, groups } = await askAbout("orders.csv", orders, "How many orders had a discount?", [lines("operation: count", "column: discount", "filters: none")]);
    expect(run?.call?.args).toEqual({ document_id: "t", metrics: ["count"], filters: [{ column: "discount", op: "not_empty" }] });
    expect(groups?.[0]?.count).toBe(3);
  });

  it("leaves out a closing total row that adds up a column", async () => {
    const invoice = ["# Invoice", "", "| Item | Qty | Amount |", "| --- | --- | --- |", "| Pens | 10 | 25.00 |", "| Paper | 5 | 40.00 |", "| Ink | 2 | 35.00 |", "| **Total** | 17 | 100.00 |"].join("\n");
    const { run, groups } = await askAbout("invoice.md", invoice, "What is the total amount of the invoice?", [lines("operation: sum", "column: Amount", "filters: none")]);
    expect(run?.call?.args).toEqual({ document_id: "t", metrics: ["sum:Amount"], filters: [{ column: "Item", op: "!=", value: "**Total**" }] });
    expect(groups?.[0]).toMatchObject({ count: 3, values: { "sum:Amount": 100 } });
    // A last row that does not add up is a row like the others.
    const odd = invoice.replace("| **Total** | 17 | 100.00 |", "| Total | 3 | 12.00 |");
    const kept = await askAbout("invoice.md", odd, "What is the total amount?", [lines("operation: sum", "column: Amount", "filters: none")]);
    expect(kept.run?.call?.args).toEqual({ document_id: "t", metrics: ["sum:Amount"] });
  });

  it("sums a column whose empty amounts are dashes, and takes a date column for min and max", async () => {
    const statement = [
      "| תאריך | תיאור | חובה | זכות |",
      "| --- | --- | --- | --- |",
      "| 2026-02-02 | משכורת | - | 12500 |",
      "| 2026-02-05 | שכר דירה | 5200 | - |",
      "| 2026-02-09 | סופר | 430.5 | - |",
      "| 2026-02-11 | החזר | - | 40 |",
    ].join("\n");
    const debit = await askAbout("statement.md", statement, "מה סך החובה?", [lines("operation: sum", "column: חובה", "filters: none")]);
    expect(debit.run).toMatchObject({ outcome: "ran", asks: 1 });
    expect(debit.groups?.[0]?.values["sum:חובה"]).toBe(5630.5);
    const earliest = await askAbout("statement.md", statement, "What is the earliest date?", [lines("operation: min", "column: תאריך", "filters: none")]);
    expect(earliest.run?.call?.args).toEqual({ document_id: "t", metrics: ["min:תאריך"] });
    expect(earliest.groups?.[0]?.values["min:תאריך"]).toBe("2026-02-02");
  });

  it("finds a value in a column with no full list too, and a long value by the start the form shows", async () => {
    const names = Array.from({ length: 60 }, (_, at) => `Reporter ${at + 1}`);
    const tickets = ["id,assignee,reporter", ...Array.from({ length: 120 }, (_, at) => `${at + 1},${at % 2 ? "Alice" : "Bob"},${at === 7 ? "Alice" : names[at % 60]}`)].join("\n");
    const twice = await askAbout("tickets.csv", tickets, "How many tickets did Alice report?", [lines("operation: count", "filters: Alice"), lines("operation: count", "filters: reporter = Alice")]);
    expect(twice.run?.misses).toMatchObject([{ ask: 1, field: "filters", value: "Alice", reason: "is in 2 columns: assignee and reporter" }]);
    expect(twice.groups?.[0]?.count).toBe(1);

    const plan = "Enterprise annual subscription with premium support and dedicated onboarding (EMEA)";
    const plans = ["plan,seats", `${plan},40`, "Starter monthly,3", "Team monthly,12", `${plan},10`].join("\n");
    const cut = `${plan.slice(0, 80)}…`;
    const { run, requests } = await askAbout("plans.csv", plans, "How many seats are on the enterprise plan?", [lines("operation: sum", "column: seats", `filters: ${cut}`)]);
    expect(formText(requests[0]!)).toContain(`  plan: ${cut}; Starter monthly; Team monthly\n`);
    expect(run?.call?.args).toMatchObject({ filters: [{ column: "plan", op: "=", value: plan }] });
  });

  it("records a form too long for the window as skipped, with no ask", async () => {
    const header = Array.from({ length: 40 }, (_, at) => `${"a column with a long name ".repeat(3)}${at + 1}`);
    const wide = [header.join(","), ...Array.from({ length: 5 }, (_, row) => header.map((_, at) => `value ${row} ${at}`).join(","))].join("\n");
    const store = new MemoryDocumentStore();
    await store.put(await ingestDocument({ id: "wide", name: "wide.csv", text: wide }));
    const scripted = scriptedModel([{ text: "Done." }], { capabilities: { ...CAPABILITIES, contextTokens: 1_024 } });
    const result = await askWithHarness({ store, model: scripted.model, documentIds: ["wide"], messages: user(`Which value is the largest? ${"Tell me all about it. ".repeat(20)}`) });
    expect(scripted.requests.map((record) => record.request.purpose)).toEqual([undefined]);
    expect(result.skills).toEqual([{ skill: "table-number", picks: {}, asks: 0, outcome: "skipped", misses: [], reason: "too long" }]);
    expect(skillEvents(result)).toHaveLength(1);
  });

  it("is not asked when an extra tool is named aggregate_table, or when the last message is not the user's", async () => {
    const extra = await askAbout("sales.csv", SALES, EUROPE_QUESTION, [], {
      extraTools: [
        {
          declaration: { name: "aggregate_table", description: "The app's own table tool.", parameters: { type: "object", properties: {} } },
          execute: async () => ({ total: 1 }),
        },
      ],
    });
    expect(extra.requests.map((request) => request.purpose)).toEqual([undefined]);
    expect(extra.result.skills).toBeUndefined();
    const scripted = scriptedModel([], { capabilities: CAPABILITIES });
    const asked = askWithHarness({
      store: await storeWith("sales"),
      model: scripted.model,
      documentIds: ["sales"],
      messages: [...user(EUROPE_QUESTION), { role: "assistant", text: "Europe made 1." }],
    });
    await expect(asked).rejects.toThrow("The last message in `messages` must be a user message.");
    expect(scripted.requests).toHaveLength(0);
  });
});

describe("parseSkill", () => {
  const edited = (from: string, to: string) => {
    expect(TABLE_NUMBER_SKILL).toContain(from);
    return TABLE_NUMBER_SKILL.replace(from, to);
  };

  it("reads the built-in skill, which is what BUILTIN_SKILLS holds, with any line ending", () => {
    const skill = parseSkill(TABLE_NUMBER_SKILL);
    expect(skill).toEqual({
      name: "table-number",
      description: "A number from a table: a total, count, average, largest or smallest value",
      appliesTo: "table",
      steps: [
        {
          kind: "ask",
          fields: [
            { name: "operation", choices: ["sum", "count", "average", "min", "max", "none"] },
            { name: "column", source: "table-columns" },
            { name: "filters", source: "table-values" },
            { name: "group", source: "table-groups" },
          ],
        },
        { kind: "tool", tool: "aggregate_table" },
      ],
      body: "Give the number and say what was counted or added up. Use only numbers from the result.",
    });
    expect(BUILTIN_SKILLS).toEqual([skill]);
    // Frozen through and through: every question shares them.
    const ask = BUILTIN_SKILLS[0]!.steps[0];
    if (ask?.kind !== "ask") throw new Error("The built-in skill starts with an ask.");
    expect([BUILTIN_SKILLS, BUILTIN_SKILLS[0], ask, ask.fields, ask.fields[0]].map((value) => Object.isFrozen(value))).toEqual([true, true, true, true, true]);
    expect(parseSkill(`\n${TABLE_NUMBER_SKILL.replaceAll("\n", "\r\n")}`)).toEqual(skill);
  });

  it("names the line of an unknown step, source, tool or key", () => {
    expect(() => parseSkill(edited("  - tool: aggregate_table", "  - run: aggregate_table"))).toThrow('Line 7: unknown step "run". A step is "ask" or "tool".');
    expect(() => parseSkill(edited("column: table-columns", "column: table-rows"))).toThrow(
      'Line 6: unknown source "table-rows" for "column". The sources are "table-columns", "table-values" and "table-groups", or a list of words in [ ].',
    );
    expect(() => parseSkill(edited("tool: aggregate_table", "tool: search_document"))).toThrow(
      'Line 7: unknown tool "search_document". The tools a skill can call are "aggregate_table".',
    );
    expect(() => parseSkill(edited("applies-to: table", "applies-to: table\nauthor: me"))).toThrow(
      'Line 5: unknown key "author". A skill\'s keys are "name", "description", "applies-to" and "steps".',
    );
  });

  it("refuses what aggregate_table cannot run, and a frontmatter that is not closed", () => {
    expect(() => parseSkill(edited("[sum, count,", "[sum, total, count,"))).toThrow('aggregate_table has no operation "total".');
    expect(() => parseSkill(edited(" column: table-columns,", ""))).toThrow('"sum", "average", "min" and "max" need a column: add a field of table-columns.');
    expect(() => parseSkill(edited("group: table-groups", "group: table-groups, table: table-groups"))).toThrow(
      "aggregate_table takes one field of table-groups, and the ask has 2.",
    );
    expect(() => parseSkill(edited("  - tool: aggregate_table\n", ""))).toThrow("The skill has 1 step: a skill takes one ask step, then one tool step.");
    expect(() => parseSkill(edited("name: table-number", "name: Table Number"))).toThrow('The skill\'s name "Table Number" is not lowercase');
    expect(() => parseSkill(TABLE_NUMBER_SKILL.replace(/\n---\n/, "\n"))).toThrow('The frontmatter opened on line 1 has no closing "---" line.');
  });

  it("refuses field names a reply's lines could not tell apart, and the name question", () => {
    expect(() => parseSkill(edited("group: table-groups", "filter: table-groups"))).toThrow(
      'Line 6: the fields "filters" and "filter" differ only by a final "s", so a reply\'s lines could not tell them apart.',
    );
    expect(() => parseSkill(edited("group: table-groups", "question: table-groups"))).toThrow(
      'Line 6: a field is named "question", which the form uses for the question itself.',
    );
  });
});

/** The number of the aggregate result in the latest tool round. */
const evidence =
  (pick: (group: { count: number; values: Record<string, number> }) => number | undefined) =>
  (results: ToolResult[]): string | undefined => {
    const groups = results[0]?.groups;
    const value = Array.isArray(groups) && groups[0] ? pick(groups[0] as { count: number; values: Record<string, number> }) : undefined;
    return value === undefined ? undefined : String(value);
  };

/** A model that never calls a tool, in a 4,096-token window: the harness's call is its only evidence. */
async function askNonCaller(document: StoredDocument, question: string, plan: FakePlan): Promise<{ result: AskResult; requests: ModelRequest[] }> {
  const store = new MemoryDocumentStore();
  await store.put(document);
  const model = fakeModel({ behavior: fakeBehaviors.nonCaller, plan, contextTokens: WINDOW });
  const result = await askWithHarness({ store, model, documentIds: [document.meta.id], messages: user(question) });
  return { result, requests: model.requests };
}

describe("done when: a model that never calls a tool answers table questions with the exact number", () => {
  const last = (requests: readonly ModelRequest[]) => requests.at(-1)!;
  const sales = () => ingestDocument({ id: "sales", ...FILES.sales });

  it("the total revenue for a region of a card-sized sales file", async () => {
    const document = await sales();
    const { result, requests } = await askNonCaller(document, EUROPE_QUESTION, {
      picks: { operation: "sum", column: "revenue", filters: ["Europe"], group: "none" },
      evidenceNumber: evidence((group) => group.values["sum:revenue"]),
      answer: (number) => (number === undefined ? "I cannot tell." : `The total revenue for Europe is ${number}.`),
    });
    expect(result.coverage.sales?.placement).toBe("card");
    const round = toolRounds(last(requests))[0]!;
    expect(round.calls[0]).toMatchObject({ id: "skill_1", name: "aggregate_table" });
    expect(JSON.stringify(round.answers[0]!.result)).toContain(`"sum:revenue":${EUROPE_REVENUE}`);
    expect(result.text).toBe(`The total revenue for Europe is ${EUROPE_REVENUE}.`);
    expect(result.skills).toMatchObject([{ outcome: "ran", asks: 1 }]);
  });

  it("a count with a filter", async () => {
    const { result, requests } = await askNonCaller(await sales(), "How many orders are for the product HarnessPro?", {
      picks: { operation: "count", column: "none", filters: ["HarnessPro"], group: "none" },
      evidenceNumber: evidence((group) => group.count),
      answer: (number) => (number === undefined ? "I cannot tell." : `${number} orders are for HarnessPro.`),
    });
    expect(toolRounds(last(requests))[0]!.calls[0]!.args).toEqual({
      document_id: "sales",
      metrics: ["count"],
      filters: [{ column: "product", op: "=", value: "HarnessPro" }],
    });
    expect(result.text).toBe(`${HARNESS_PRO_ORDERS} orders are for HarnessPro.`);
    expect(result.skills).toMatchObject([{ outcome: "ran" }]);
  });

  it("the total of the Hebrew debit column of a statement", async () => {
    const document = await ingestDocument({ id: "statement", ...FILES.statement });
    const { result, requests } = await askNonCaller(document, "מה הסכום הכולל בעמודת חובה?", {
      picks: { operation: "sum", column: "חובה", filters: [], group: "none" },
      evidenceNumber: evidence((group) => group.values["sum:חובה"]),
      answer: (number) => (number === undefined ? "לא ידוע." : `הסכום הכולל בעמודת חובה הוא ${number}.`),
    });
    expect(JSON.stringify(toolRounds(last(requests))[0]!.answers[0]!.result)).toContain('"sum:חובה":5630.5');
    expect(result.text).toBe("הסכום הכולל בעמודת חובה הוא 5630.5.");
    expect(result.skills).toMatchObject([{ outcome: "ran" }]);
  });

  it("the total charged on the card ending 9012", async () => {
    const document = await ingestDocument({ id: "cards", ...FILES.cards });
    const { result, requests } = await askNonCaller(document, "What is the total amount charged on the card ending 9012?", {
      picks: { operation: "sum", column: "Amount", filters: ["Card ending 9012"], group: "none" },
      evidenceNumber: evidence((group) => group.values["sum:Amount"]),
      answer: (number) => (number === undefined ? "I cannot tell." : `The card ending 9012 was charged ${number}.`),
    });
    expect(JSON.stringify(toolRounds(last(requests))[0]!.answers[0]!.result)).toContain('"sum:Amount":1273.9');
    expect(result.text).toBe("The card ending 9012 was charged 1273.9.");
    expect(result.skills).toMatchObject([{ outcome: "ran" }]);
  });

  it("the fake that never calls tools and copies a sentence of the prompt gets the facts too", async () => {
    // previewReader writes the form's system sentence before its first line; it answers from the
    // preview until the answer step takes the result's numbers (roadmap step 4).
    const store = new MemoryDocumentStore();
    await store.put(await sales());
    const model = fakeModel({
      behavior: fakeBehaviors.previewReader,
      plan: { picks: { operation: "sum", column: "revenue", filters: ["Europe"], group: "none" }, answer: () => "The total is 10." },
      contextTokens: WINDOW,
    });
    const result = await askWithHarness({ store, model, documentIds: ["sales"], messages: user(EUROPE_QUESTION) });
    expect(result.skills).toMatchObject([{ outcome: "ran", asks: 1, misses: [] }]);
    const round = toolRounds(last(model.requests))[0]!;
    expect(round.calls[0]).toMatchObject({ id: "skill_1", name: "aggregate_table" });
    expect(JSON.stringify(round.answers[0]!.result)).toContain(`"sum:revenue":${EUROPE_REVENUE}`);
  });

  it("and without the skill the same model has no number to give", async () => {
    const store = new MemoryDocumentStore();
    await store.put(await sales());
    const model = fakeModel({
      behavior: fakeBehaviors.nonCaller,
      plan: { evidenceNumber: evidence((group) => group.values["sum:revenue"]), answer: (number) => (number === undefined ? "I cannot tell." : number) },
      contextTokens: WINDOW,
    });
    const result = await askWithHarness({ store, model, documentIds: ["sales"], messages: user(EUROPE_QUESTION), skills: false });
    expect(result.text).toBe("I cannot tell.");
  });

  it("the fake's form switches: asked again once, given up after two misses or a broken reply", async () => {
    const plan: FakePlan = {
      picks: { operation: "sum", column: "revenue", filters: ["Europe"], group: "none" },
      evidenceNumber: evidence((group) => group.values["sum:revenue"]),
      answer: (number) => `Total: ${number ?? "unknown"}.`,
    };
    const outcomes: Record<string, unknown> = {};
    for (const form of ["bad-once", "bad-twice", "broken", "none"] as const) {
      const store = new MemoryDocumentStore();
      await store.put(await sales());
      const model = fakeModel({ behavior: { tools: "never", form }, plan, contextTokens: WINDOW });
      const result = await askWithHarness({ store, model, documentIds: ["sales"], messages: user(EUROPE_QUESTION) });
      outcomes[form] = { ...(({ outcome, asks, reason }) => ({ outcome, asks, ...(reason ? { reason } : {}) }))(result.skills![0]!), text: result.text };
    }
    expect(outcomes).toEqual({
      "bad-once": { outcome: "ran", asks: 2, text: `Total: ${EUROPE_REVENUE}.` },
      "bad-twice": { outcome: "skipped", asks: 2, reason: "missed twice", text: "Total: unknown." },
      broken: { outcome: "skipped", asks: 1, reason: "unreadable", text: "Total: unknown." },
      none: { outcome: "none", asks: 1, text: "Total: unknown." },
    });
  });
});
