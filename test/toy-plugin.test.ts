// The core loop with a toy plugin and no files: the plugin's tool, text and store reach the loop,
// and nothing of the files plugin appears.
import { expect, test } from "vitest";
import {
  createHarness,
  detectLanguageDirective,
  type LoopEvent,
  type ModelMessage,
  type Plugin,
  type PluginEvent,
  type SourceStore,
  type ToolContext,
  type ToolDeclaration,
} from "../src/core/index.js";
import { scriptedModel } from "../src/testing/index.js";

const notes = {
  finalAnswer: "Stop calling tools and answer.",
  emptyReply: "Your reply was empty.",
  malformedCall: "Your tool call was malformed.",
  noAnswerText: "Write your answer as text.",
};

test("a toy plugin's tool, context blocks and store are used by the loop", async () => {
  const sources: SourceStore = { put: async () => ({ id: "s1", card: "card" }), delete: async () => {} };
  const lookup: ToolDeclaration = {
    name: "lookup",
    description: "Looks up a word in the glossary.",
    parameters: { type: "object", properties: { word: { type: "string" } }, required: ["word"] },
  };
  let given: ToolContext | undefined;
  const glossary: Plugin = {
    name: "glossary",
    start: (question) => {
      question.emit({ type: "glossary_ready", timestamp: 0 });
      return {
        tools: [
          {
            declaration: lookup,
            execute: async (args, ctx) => {
              given = ctx;
              return { meaning: `${String(args.word)}: a small language model` };
            },
          },
        ],
        context: () => [
          { placement: "system", text: "Use lookup for words of the glossary." },
          { placement: "first-user", text: "The glossary has 12 words." },
        ],
        sources,
      };
    },
  };
  const scripted = scriptedModel([
    { text: "", calls: [{ id: "c1", name: "lookup", args: { word: "SLM" } }] },
    { text: "An SLM is a small language model." },
  ]);
  const events: Array<LoopEvent | PluginEvent> = [];
  const harness = createHarness({
    model: scripted.model,
    plugins: [glossary],
    system: "You answer questions about the glossary.",
    notes,
  });

  const result = await harness.ask({
    messages: [{ role: "user", text: "What is an SLM?" }],
    onEvent: (event) => events.push(event),
  });

  const [first, second] = scripted.requests;
  expect(first?.request.system).toBe(
    `You answer questions about the glossary.\n\n${detectLanguageDirective("What is an SLM?")}\n\nUse lookup for words of the glossary.`,
  );
  expect(first?.request.messages).toEqual([
    { role: "user", parts: [{ text: "The glossary has 12 words." }, { text: "What is an SLM?" }] },
  ]);
  expect(first?.request.tools).toEqual([lookup]);
  expect(first?.request.toolChoice).toBe("auto");
  expect(second?.request.messages.at(-1)).toMatchObject({
    role: "tools",
    calls: [{ id: "c1", name: "lookup", args: { word: "SLM" } }],
    answers: [{ result: { meaning: "SLM: a small language model" } }],
  });
  expect(second?.request.toolChoice).toBe("auto");
  expect(given?.sources).toBe(sources);

  expect(events.map((event) => event.type)).toEqual([
    "glossary_ready",
    "turn_start",
    "token_budget",
    "tool_call_start",
    "tool_call_end",
    "turn_start",
    "token_budget",
    "text_delta",
    "complete",
  ]);
  expect((events.at(-1) as Extract<LoopEvent, { type: "complete" }>).result).toBe(result);
  expect(result.events.length).toBe(events.length);
  expect(result.events.every((event, at) => event === events[at])).toBe(true);

  expect(Object.keys(result)).toEqual([
    "text",
    "answered",
    "turns",
    "finishReason",
    "usage",
    "toolTurns",
    "steps",
    "budgetSnapshots",
    "events",
    "finalSentTokens",
    "tokenScale",
  ]);
  expect(result.text).toBe("An SLM is a small language model.");
  expect(result.answered).toBe(true);
  expect(result.turns).toBe(2);
  expect(result.steps.map((step) => [step.name, step.describe, step.summary])).toEqual([["lookup", "lookup", "ok"]]);
  // No thinkingBudgetTokens: this model does not switch thinking off, so no budget applies.
  expect(Object.keys(result.budgetSnapshots[0] ?? {})).toEqual([
    "turn",
    "contextTokens",
    "systemTokens",
    "historyTokens",
    "activeToolsTokens",
    "standInsTokens",
    "totalSentTokens",
    "freeTokens",
    "tokenScale",
    "toolListTokens",
    "outputTokens",
  ]);
  expect(result.budgetSnapshots[0]?.contextTokens).toBe(8_192);
});

const declare = (name: string): ToolDeclaration => ({
  name,
  description: `The ${name} tool.`,
  parameters: { type: "object", properties: {} },
});

test("a tool with no rules of its own gets the core's stand-in and the plain cut", async () => {
  const page = { page: "lorem ipsum ".repeat(200) };
  const plugin: Plugin = {
    name: "toy",
    start: () => ({
      tools: [
        { declaration: declare("lookup"), execute: async () => ({ meaning: "lorem ipsum ".repeat(45) }) },
        { declaration: declare("fetch"), execute: async () => page, standIn: () => undefined },
      ],
    }),
  };
  const scripted = scriptedModel([
    { text: "", calls: [{ id: "c1", name: "lookup", args: {} }, { id: "c2", name: "fetch", args: {} }] },
    { text: "Done." },
  ]);
  const harness = createHarness({
    model: scripted.model,
    plugins: [plugin],
    system: "You use tools.",
    notes,
    contextTokens: 300,
    keepFullRounds: 0,
  });

  await harness.ask({ messages: [{ role: "user", text: "Look it up." }] });

  const answers = (scripted.requests[1]?.request.messages.at(-1) as Extract<ModelMessage, { role: "tools" }>).answers;
  expect(answers.map((answer) => answer.result)).toEqual([
    { dropped: true, note: "Masked stand-in: tool result omitted to save context tokens." },
    { truncated: true, partial: expect.any(String), note: "Result cut to size limit. Request a narrower range." },
  ]);
  expect(JSON.stringify(page).startsWith(String(answers[1]?.result.partial))).toBe(true);
});

test("a call whose name is not a string is answered as an unknown tool", async () => {
  const plugin: Plugin = {
    name: "toy",
    start: () => ({
      tools: [{ declaration: declare("clock"), execute: async () => ({}) }],
    }),
  };
  const scripted = scriptedModel([
    { text: "", calls: [{ id: "c1", name: 7 as unknown as string, args: {} }] },
    { text: "Done." },
  ]);
  const harness = createHarness({ model: scripted.model, plugins: [plugin], system: "You use tools.", notes });

  const result = await harness.ask({ messages: [{ role: "user", text: "What time is it?" }] });

  expect(result.answered).toBe(true);
  expect(result.steps.map((step) => [step.describe, step.error])).toEqual([["7", "Unknown tool: 7"]]);
});

test("a plugin's first calls run as turn 1, before the model's first request", async () => {
  const plugin: Plugin = {
    name: "toy",
    start: () => ({
      tools: [{ declaration: declare("clock"), execute: async () => ({ time: "12:00" }) }],
      firstCalls: () => [{ id: "f1", name: "clock", args: {} }],
    }),
  };
  const scripted = scriptedModel([{ text: "It is noon." }, { text: "It is noon." }]);
  const events: Array<LoopEvent | PluginEvent> = [];
  const harness = createHarness({ model: scripted.model, plugins: [plugin], system: "You use tools.", notes });

  const result = await harness.ask({ messages: [{ role: "user", text: "What time is it?" }], onEvent: (event) => events.push(event) });

  expect(scripted.requests).toHaveLength(1);
  expect(scripted.requests[0]?.request.messages.at(-1)).toMatchObject({
    role: "tools",
    calls: [{ id: "f1", name: "clock", args: {} }],
    answers: [{ result: { time: "12:00" } }],
  });
  expect(result.text).toBe("It is noon.");
  expect(result.turns).toBe(2);
  expect(result.steps.map((step) => [step.id, step.turn, step.name])).toEqual([["f1", 1, "clock"]]);
  expect(events.map((event) => event.type)).toEqual([
    "turn_start",
    "tool_call_start",
    "tool_call_end",
    "turn_start",
    "token_budget",
    "text_delta",
    "complete",
  ]);

  // With one turn there is no room for them: the model answers at once.
  const single = createHarness({ model: scripted.model, plugins: [plugin], system: "You use tools.", notes, maxTurns: 1 });
  expect((await single.ask({ messages: [{ role: "user", text: "What time is it?" }] })).steps).toEqual([]);
  expect(scripted.requests[1]?.request.messages).toEqual([{ role: "user", parts: [{ text: "What time is it?" }] }]);
});

test("every first call runs in turn 1, however many: callsPerTurn holds the model's own replies", async () => {
  const plugin: Plugin = {
    name: "toy",
    start: () => ({
      tools: [{ declaration: declare("clock"), execute: async () => ({ time: "12:00" }) }],
      firstCalls: () => [1, 2, 3].map((at) => ({ id: `f${at}`, name: "clock", args: {} })),
    }),
  };
  const scripted = scriptedModel([{ text: "It is noon." }]);
  const harness = createHarness({ model: scripted.model, plugins: [plugin], system: "You use tools.", notes, callsPerTurn: 1 });
  const result = await harness.ask({ messages: [{ role: "user", text: "What time is it?" }] });
  expect(result.steps.map((step) => [step.id, step.error])).toEqual([
    ["f1", undefined],
    ["f2", undefined],
    ["f3", undefined],
  ]);
});

test("a plugin reads the question's messages as a frozen copy", async () => {
  const messages = [{ role: "user" as const, text: "What time is it?" }];
  let edit: unknown;
  const plugin: Plugin = {
    name: "toy",
    start: (question) => {
      const first = question.messages?.[0];
      expect(question.messages).not.toBe(messages);
      expect([Object.isFrozen(question.messages), Object.isFrozen(first)]).toEqual([true, true]);
      try {
        if (first && "text" in first) (first as { text: string }).text = "EDITED";
      } catch (error) {
        edit = error;
      }
      return {};
    },
  };
  const scripted = scriptedModel([{ text: "It is noon." }]);
  const harness = createHarness({ model: scripted.model, plugins: [plugin], system: "You answer.", notes });
  await harness.ask({ messages });
  expect(edit).toBeInstanceOf(TypeError);
  expect(messages[0]!.text).toBe("What time is it?");
  expect(scripted.requests[0]?.request.messages).toEqual([{ role: "user", parts: [{ text: "What time is it?" }] }]);
});
