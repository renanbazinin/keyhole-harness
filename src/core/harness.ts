import { modelErrorOf, safeErrorMessage, withRetry } from "./errors.js";
import { detectLanguageDirective } from "./language.js";
import { defaultStandIn, maskRounds, plainCut } from "./masking.js";
import { detectRepetition, trimRepeatedTail } from "./repetition.js";
import { stepLine } from "./text-utils.js";
import { estimateTokens } from "./tokens.js";
import { parseToolCallsFromText } from "./tool-parser.js";
import type {
  BudgetSnapshot,
  ChatMessage,
  ChatTurn,
  ContextBlock,
  Harness,
  HarnessConfig,
  HarnessResult,
  LoopEvent,
  ModelAdapter,
  ModelCapabilities,
  ModelMessage,
  ModelReply,
  ModelRequest,
  ModelTextMessage,
  ModelToolRound,
  ModelUsage,
  PluginEvent,
  Question,
  QuestionContext,
  QuestionHooks,
  SendHooks,
  ToolAnswer,
  ToolCall,
  ToolDefinition,
  ModelPart,
  ToolResult,
  ToolStepRecord,
  ToolTurn,
} from "./types.js";

const DEFAULT_MAX_TURNS = 8;
const DEFAULT_CALLS_PER_TURN = 8;
const DEFAULT_KEEP_FULL_ROUNDS = 2;
const DEFAULT_CONTEXT_TOKENS = 8_192;
const DEFAULT_THINKING_SHARE = 0.5;
/** Room kept between the request and the end of the window, for the error of the estimate: 2% of
 *  the window, at least 32 tokens. */
const MARGIN_SHARE = 0.02;
const MIN_MARGIN_TOKENS = 32;
/** The fewest output tokens a request asks for, even when the request fills the window. */
const MIN_OUTPUT_TOKENS = 64;
/** A thinking budget under this is no thinking at all: the request asks for none. */
const MIN_THINKING_TOKENS = 128;
/** The stream is checked for a loop at most once per this many new characters. */
const LOOP_CHECK_CHARACTERS = 32;
/** What the chat format adds for each message: its role's markers, 5 tokens in ChatML (Qwen) and in
 *  Gemma's turns. */
const MESSAGE_TOKENS = 5;
/** What the chat format adds to every request: the opening of the reply (3 tokens in ChatML and in
 *  Gemma's turns), and the token that starts a prompt in the formats that have one. */
export const REPLY_TOKENS = 4;
/** A reply's count of its request, against the estimate before the scale, outside which it teaches
 *  nothing about the scale. Under half, it is likely the count of only the part a server read anew
 *  after reusing a cached prompt; over two and a half times, of a template's fixed text around a
 *  small request. A starting scale is kept inside the same range. */
const MIN_OBSERVED_RATIO = 0.5;
const MAX_OBSERVED_RATIO = 2.5;
/** How far under a request's count the estimate can be, as a share of the estimate: the pre-send
 *  guard keeps this room too, so the answer keeps its own. The largest miss on an English, code or
 *  data text of 600 characters or more in test/fixtures/token-counts.json is under it. */
export const ESTIMATE_ERROR_SHARE = 0.08;

export function toInitialMessages(given: readonly ChatMessage[]): ModelMessage[] {
  const out: ModelMessage[] = given.map((msg): ModelMessage => {
    if (msg.role === "tools") {
      const answers: ToolAnswer[] = msg.calls.map(({ result, ...call }) => ({ call, result }));
      return {
        role: "tools",
        calls: answers.map((a) => a.call),
        answers,
      };
    }
    const role = msg.role === "user" ? "user" : "assistant";
    if ("parts" in msg) {
      return { role, parts: msg.parts.map((p) => ({ text: p.text })) };
    }
    return { role, parts: [{ text: msg.text }] };
  });
  if (out.at(-1)?.role !== "user") {
    throw new Error("The last message in `messages` must be a user message.");
  }
  return out;
}

/**
 * A tool round's call in tokens, as sent. With the adapter's `toolCallText`, that text: the round's
 * first call carries the markers of the message the calls make (5 tokens), and each later one the
 * line that joins it to the one before. Without it, the call's name and arguments, and 8 tokens.
 */
export function estimateToolCallTokens(call: ToolCall, index: number, capabilities?: ModelCapabilities): number {
  const write = capabilities?.toolCallText;
  if (!write) return estimateTokens(`${call.name}${JSON.stringify(call.args)}`) + 8;
  return estimateTokens(write(call)) + (index === 0 ? MESSAGE_TOKENS : 1);
}

/** A tool round's result in tokens, as sent: as `estimateToolCallTokens`, with the adapter's
 *  `toolResultText` and the message the results make; without it, the result's JSON and 8 tokens. */
export function estimateToolResultTokens(
  call: ToolCall,
  result: ToolResult,
  index: number,
  capabilities?: ModelCapabilities,
): number {
  const write = capabilities?.toolResultText;
  if (!write) return estimateTokens(JSON.stringify(result)) + 8;
  return estimateTokens(write(call, result)) + (index === 0 ? MESSAGE_TOKENS : 1);
}

/**
 * A message in tokens, as sent: its text, the chat format's markers (5 tokens), and a token for the
 * blank line that joins two of its parts. A tool round counts its calls and results as the adapter
 * writes them (`estimateToolCallTokens`, `estimateToolResultTokens`).
 */
export function estimateMessageTokens(msg: ModelMessage, capabilities?: ModelCapabilities): number {
  if (msg.role === "tools") {
    let tok = 0;
    msg.calls.forEach((c, i) => (tok += estimateToolCallTokens(c, i, capabilities)));
    msg.answers.forEach((a, i) => (tok += estimateToolResultTokens(a.call, a.result, i, capabilities)));
    return tok;
  }
  let tok = MESSAGE_TOKENS + Math.max(0, msg.parts.length - 1);
  for (const p of msg.parts) tok += estimateTokens(p.text);
  return tok;
}

/** The system text in tokens, as sent: the text and the chat format's markers. None without text. */
export function estimateSystemTokens(system: string): number {
  return system ? estimateTokens(system) + MESSAGE_TOKENS : 0;
}

/**
 * The token scale a question starts from: `given` (the last question's `tokenScale` with the same
 * model, so what its usage reports taught the loop carries over), else the adapter's
 * `capabilities.tokenScale`, else 1. A given scale outside what the replies' counts can teach (0.5 to
 * 2.5) is brought inside it.
 */
export function startingTokenScale(given: number | undefined, model: ModelAdapter): number {
  if (given !== undefined) {
    if (typeof given !== "number" || !Number.isFinite(given) || given <= 0) {
      throw new Error(`tokenScale must be a positive finite number, got ${String(given)}.`);
    }
    return Math.min(MAX_OBSERVED_RATIO, Math.max(MIN_OBSERVED_RATIO, given));
  }
  const own = model.capabilities.tokenScale;
  return typeof own === "number" && Number.isFinite(own) && own > 0 ? own : 1;
}

/**
 * The room the loop keeps free for the answer: a request that fills the window leaves the model
 * nothing to write with, and its answer is cut off. An eighth of the window, at least 512 tokens
 * (about 380 words) and at most 2,048, but never more than a quarter of it: in 4,096 tokens, 512.
 */
export function answerRoomFor(contextTokens: number): number {
  return Math.min(Math.floor(contextTokens / 4), 2_048, Math.max(512, Math.floor(contextTokens / 8)));
}

/**
 * The largest request the loop sends in a window of `contextTokens`, in scaled tokens: the rest of
 * the window after the answer's room, less the room for the estimate being under the request's count
 * (ESTIMATE_ERROR_SHARE of it), so that an estimate that far under still leaves the answer its room.
 * In 4,096 tokens, 3,318.
 */
export function requestTokensFor(contextTokens: number): number {
  return Math.floor((contextTokens - answerRoomFor(contextTokens)) / (1 + ESTIMATE_ERROR_SHARE));
}

/**
 * The scale after a reply that counted its request: 70% the scale, 30% the reply's count over the
 * estimate before the scale. A count far from the estimate (under half, over two and a half times) is
 * left out: it is likely not a count of the whole request, or not of its text. An adapter whose
 * server reads only the new part of a request reports the whole count all the same (WebLLM does).
 */
export function calibratedTokenScale(scale: number, estimatedSentTokens: number, reportedInputTokens: number | undefined): number {
  if (typeof reportedInputTokens !== "number" || !(reportedInputTokens > 0) || !(estimatedSentTokens > 0)) return scale;
  const observed = reportedInputTokens / (estimatedSentTokens / scale);
  if (!(observed >= MIN_OBSERVED_RATIO && observed <= MAX_OBSERVED_RATIO)) return scale;
  return Math.round((0.7 * scale + 0.3 * observed) * 1000) / 1000;
}

function shrinkActiveRoundResults(
  messages: ModelMessage[],
  shrinkOf: (call: ToolCall, result: ToolResult, characters: number) => ToolResult,
): { messages: ModelMessage[]; changed: boolean } {
  let changed = false;
  const out = messages.map((msg): ModelMessage => {
    if (msg.role !== "tools") return msg;
    const newAnswers = msg.answers.map((ans) => {
      const len = JSON.stringify(ans.result).length;
      if (len <= 700 || ans.result.dropped === true) return ans;
      changed = true;
      return { call: ans.call, result: shrinkOf(ans.call, ans.result, Math.max(500, Math.floor(len * 0.5))) };
    });
    return changed ? { role: "tools", calls: msg.calls, answers: newAnswers } : msg;
  });
  return { messages: out, changed };
}

/** A message as the plugins see it (QuestionContext.messages): a frozen copy, so that a plugin can
 *  change neither the caller's messages nor the request the loop makes of them. */
function frozenMessage(message: ChatMessage): ChatMessage {
  if (message.role === "tools") {
    return Object.freeze({ ...message, calls: Object.freeze(message.calls.map((call) => Object.freeze({ ...call }))) as ToolTurn["calls"] });
  }
  if ("parts" in message) {
    return Object.freeze({ ...message, parts: Object.freeze(message.parts.map((part) => Object.freeze({ ...part }))) as ModelPart[] });
  }
  return Object.freeze({ ...message });
}

/** The window: the configured number (default 8,192), lowered by the model's own limit. */
function windowOf(config: HarnessConfig): number {
  const given = config.contextTokens;
  if (given !== undefined && (typeof given !== "number" || !Number.isFinite(given) || given <= 0)) {
    throw new Error(`contextTokens must be a positive finite number, got ${String(given)}.`);
  }
  const own = given === undefined ? DEFAULT_CONTEXT_TOKENS : Math.trunc(given);
  const limit = config.model.capabilities.contextTokens;
  return typeof limit === "number" && Number.isFinite(limit) && limit > 0 ? Math.min(own, Math.trunc(limit)) : own;
}

/** Thinking's share of the output room: the configured number (default 0.5), from 0 to 1. */
function thinkingShareOf(config: HarnessConfig): number {
  const given = config.thinkingShare;
  if (given === undefined) return DEFAULT_THINKING_SHARE;
  if (typeof given !== "number" || !Number.isFinite(given) || given < 0 || given > 1) {
    throw new Error(`thinkingShare must be a finite number from 0 to 1, got ${String(given)}.`);
  }
  return given;
}

/** Why the loop stopped a request before the model finished it. */
type Stop =
  | { kind: "thinking"; reason: "budget" | "loop"; thinkingTokens: number; budgetTokens: number }
  | { kind: "text" };

/**
 * The loop for small models: one question at a time, every request kept inside the model's window.
 * - Resilient small-LLM tool-call parsing & 1-retry empty/malformed nudges
 * - Repeated-call pointers (`same_as_tool_turn`) & consecutive-error hints, by the tools' own rules
 * - Deterministic stand-ins for old tool rounds (`keepFullRounds`, default 2)
 * - Provider usage EMA token-scale calibration & context-overflow shrink-and-retry
 * - Output room sized from the window (`maxOutputTokens` on every request), and stops for thinking
 *   and answers that loop. With an adapter that switches thinking off, a thinking budget
 *   (`thinkingShare`), and an answer step with thinking off after thinking is stopped
 * - Plugins add tools, text for the request, events, and fields of the snapshots and the result
 */
export function createHarness(config: HarnessConfig): Harness {
  return {
    async ask(question: Question): Promise<HarnessResult> {
      const { model } = config;
      const { signal } = question;
      signal?.throwIfAborted();

      const events: Array<LoopEvent | PluginEvent> = [];
      const emit = (event: LoopEvent | PluginEvent) => {
        events.push(event);
        question.onEvent?.(event);
      };

      const contextTokens = windowOf(config);
      const thinkingShare = thinkingShareOf(config);
      // What the estimates are multiplied by, learned from the replies' counts of their requests.
      let tokenScale = startingTokenScale(config.tokenScale, model);
      // Room kept free for the answer, and the largest request the pre-send guard lets through.
      const answerRoom = answerRoomFor(contextTokens);
      const requestTokens = requestTokensFor(contextTokens);

      // What the model may write in a request: the rest of the window, less a margin for the error of
      // the estimate. At least 64 tokens, and never more than the model's own output limit.
      const margin = Math.max(MIN_MARGIN_TOKENS, Math.ceil(contextTokens * MARGIN_SHARE));
      const outputLimit = model.capabilities.outputTokens;
      const outputCap =
        typeof outputLimit === "number" && Number.isFinite(outputLimit) && outputLimit >= 1 ? Math.floor(outputLimit) : undefined;
      const outputTokensFor = (sentTokens: number): number => {
        const room = Math.max(MIN_OUTPUT_TOKENS, contextTokens - sentTokens - margin);
        return outputCap === undefined ? room : Math.min(room, outputCap);
      };
      // Thinking gets its share of that room, and the answer keeps its own (answerRoom). A budget
      // under 128 tokens is 0: the request then asks for no thinking.
      const thinkingBudgetFor = (outputTokens: number): number => {
        const budget = Math.min(Math.floor(outputTokens * thinkingShare), outputTokens - answerRoom);
        return budget < MIN_THINKING_TOKENS ? 0 : budget;
      };
      // The loop holds thinking to its budget, and takes the answer step after a stop, only when the
      // adapter can switch thinking off: the answer step asks for none, and a model that kept thinking
      // would only think again. With any other adapter no budget applies.
      const switchesThinkingOff = model.capabilities.switchesThinkingOff === true;

      const usageTotals: ModelUsage & { requests: number } = {
        requests: 0,
        inputTokens: 0,
        cachedInputTokens: 0,
        outputTokens: 0,
        thoughtTokens: 0,
      };

      const lastUserMsg = [...question.messages]
        .reverse()
        .find((m): m is ChatTurn | ModelTextMessage => m.role === "user");
      const latestUserText = !lastUserMsg
        ? ""
        : "parts" in lastUserMsg
          ? lastUserMsg.parts.map((p) => p.text).join("\n")
          : lastUserMsg.text;

      const maxTurns = Math.max(1, Math.trunc(config.maxTurns ?? DEFAULT_MAX_TURNS));

      // The plugins start the question. Only a promise is awaited.
      const context: QuestionContext = {
        model,
        contextTokens,
        userText: latestUserText,
        messages: Object.freeze(question.messages.map(frozenMessage)),
        maxTurns,
        tokenScale,
        signal,
        emit,
        addUsage: (u) => {
          usageTotals.requests++;
          usageTotals.inputTokens += u.inputTokens ?? 0;
          usageTotals.cachedInputTokens += u.cachedInputTokens ?? 0;
          usageTotals.outputTokens += u.outputTokens ?? 0;
          usageTotals.thoughtTokens += u.thoughtTokens ?? 0;
        },
      };
      const hooks: QuestionHooks[] = [];
      for (const plugin of config.plugins ?? []) {
        const started = plugin.start(context);
        hooks.push(typeof (started as { then?: unknown }).then === "function" ? await started : (started as QuestionHooks));
      }

      const baseMessages = toInitialMessages(question.messages);
      const languageDirective = detectLanguageDirective(latestUserText);

      const budgetSnapshots: BudgetSnapshot[] = [];
      const steps: ToolStepRecord[] = [];
      const toolTurns: ToolTurn[] = [];

      // Helper to record model usage & EMA calibrate tokenScale
      const recordUsage = (estimatedSentTokens: number, reply: ModelReply) => {
        usageTotals.requests++;
        if (reply.usage) {
          usageTotals.inputTokens += reply.usage.inputTokens ?? 0;
          usageTotals.cachedInputTokens += reply.usage.cachedInputTokens ?? 0;
          usageTotals.outputTokens += reply.usage.outputTokens ?? 0;
          usageTotals.thoughtTokens += reply.usage.thoughtTokens ?? 0;
          tokenScale = calibratedTokenScale(tokenScale, estimatedSentTokens, reply.usage.inputTokens);
        }
      };

      // The plugins' text for the request.
      const blocks: ContextBlock[] = [];
      for (const h of hooks) {
        if (h.context) blocks.push(...h.context());
      }

      const systemBlocks = blocks.filter((b) => b.placement === "system").map((b) => b.text);
      const system = [config.system, languageDirective, ...systemBlocks].filter(Boolean).join("\n\n");

      // First-user blocks become ONE part in front of the first user message.
      const firstUserBlocks = blocks.filter((b) => b.placement === "first-user" && b.text).map((b) => b.text);
      const workingMessages: ModelMessage[] = baseMessages.map((m) =>
        m.role === "tools" ? { ...m } : { role: m.role, parts: m.parts.map((p) => ({ text: p.text })) },
      );
      if (firstUserBlocks.length > 0) {
        const firstUser = workingMessages.find((m): m is ModelTextMessage => m.role === "user");
        if (firstUser) {
          firstUser.parts = [{ text: firstUserBlocks.join("\n\n") }, ...firstUser.parts];
        }
      }

      const systemTokensBase = estimateSystemTokens(system);
      const blockTokensBases = firstUserBlocks.map((text) => estimateTokens(text));
      const allBlocksTokensBase = blockTokensBases.reduce((sum, tokens) => sum + tokens, 0);

      // The tools of every plugin, in plugin order. The later definition of a name wins.
      const tools = hooks.flatMap((h) => h.tools ?? []);
      const declarations = tools.filter((t) => !t.hidden).map((t) => t.declaration);
      const toolsByName = new Map<string, ToolDefinition>();
      for (const tool of tools) toolsByName.set(tool.declaration.name, tool);
      const sources = hooks.find((h) => h.sources)?.sources;

      const callsPerTurn = Math.max(1, Math.trunc(config.callsPerTurn ?? DEFAULT_CALLS_PER_TURN));
      let keepFullRounds = Math.max(0, Math.trunc(config.keepFullRounds ?? DEFAULT_KEEP_FULL_ROUNDS));

      const needTools = declarations.length > 0;
      // The tool list goes with a request when there are tools, and takes room like any text: as the
      // adapter writes it (`capabilities.toolListText`), else as JSON. It may differ between the tools
      // phase (toolChoice "auto") and the answer (toolChoice "none").
      const toolListTokensBase = { auto: 0, none: 0 };
      if (needTools) {
        const write = model.capabilities.toolListText;
        for (const choice of ["auto", "none"] as const) {
          toolListTokensBase[choice] = estimateTokens(write ? write(declarations, choice) : JSON.stringify(declarations));
        }
      }
      const notes = config.notes;
      // Calls the plugins make in the model's place, as turn 1.
      const firstCalls = needTools ? hooks.flatMap((h) => h.firstCalls?.() ?? []) : [];

      const standInOf = (call: ToolCall, result: ToolResult): ToolResult | undefined => {
        const tool = toolsByName.get(call.name);
        return tool?.standIn ? tool.standIn(call, result) : defaultStandIn(call, result);
      };
      const shrinkOf = (call: ToolCall, result: ToolResult, characters: number): ToolResult => {
        const tool = toolsByName.get(call.name);
        return tool?.shrink ? tool.shrink(result, characters) : plainCut(result, characters);
      };

      const executedHistory: Array<{
        turn: number;
        call: ToolCall;
        result: ToolResult;
      }> = [];
      let lastFailKind: string | undefined;
      let consecutiveFailures = 0;

      // `sentMsgs`: the messages of the request, as it is sent. `phase`: the request's tool choice (its
      // tool list may differ). `thinkingOff`: the request asks for no thinking, whatever room it leaves.
      const buildSnapshot = (
        turn: number,
        sentMsgs: readonly ModelMessage[],
        phase: "tools" | "final",
        thinkingOff: boolean,
      ): { snapshot: BudgetSnapshot; totalSentTokens: number; outputTokens: number; thinkingBudgetTokens: number } => {
        const systemTokens = Math.ceil(systemTokensBase * tokenScale);
        let blocksTokens = 0;
        for (const base of blockTokensBases) blocksTokens += Math.ceil(base * tokenScale);
        // Every text message sent: the chat, the notes the loop added, and a nudge. The plugins'
        // first-user blocks, in the first user message, are blocksTokens; the rest of their part (its
        // place in the message, the blank lines between blocks) is history, and so is the opening of
        // the reply that the chat format adds to the request.
        let textTokens = 0;
        for (const m of sentMsgs) {
          if (m.role !== "tools") textTokens += estimateMessageTokens(m);
        }
        const historyTokens = Math.ceil((textTokens - allBlocksTokensBase + REPLY_TOKENS) * tokenScale);

        // Tool rounds, as the adapter writes them. A stand-in's markers count with it.
        let activeToolsTokens = 0;
        let standInsTokens = 0;
        for (const m of sentMsgs) {
          if (m.role !== "tools") continue;
          m.calls.forEach((c, i) => {
            activeToolsTokens += Math.ceil(estimateToolCallTokens(c, i, model.capabilities) * tokenScale);
          });
          m.answers.forEach((a, i) => {
            const tok = Math.ceil(estimateToolResultTokens(a.call, a.result, i, model.capabilities) * tokenScale);
            if (a.result.dropped === true) standInsTokens += tok;
            else activeToolsTokens += tok;
          });
        }

        const toolListTokens = Math.ceil(toolListTokensBase[phase === "final" ? "none" : "auto"] * tokenScale);

        const totalSentTokens =
          systemTokens + blocksTokens + historyTokens + activeToolsTokens + standInsTokens + toolListTokens;
        const outputTokens = outputTokensFor(totalSentTokens);
        const thinkingBudgetTokens = thinkingOff ? 0 : thinkingBudgetFor(outputTokens);

        let snapshot: BudgetSnapshot = {
          turn,
          contextTokens,
          systemTokens,
          historyTokens,
          activeToolsTokens,
          standInsTokens,
          totalSentTokens,
          freeTokens: Math.max(0, contextTokens - totalSentTokens),
          tokenScale,
          toolListTokens,
          outputTokens,
          // Only where the loop holds thinking to it.
          ...(switchesThinkingOff ? { thinkingBudgetTokens } : {}),
        };
        for (const h of hooks) {
          if (h.snapshot) snapshot = h.snapshot(snapshot);
        }
        // The loop goes by its own numbers, whatever the plugins did to the snapshot.
        return { snapshot, totalSentTokens, outputTokens, thinkingBudgetTokens };
      };

      let thinkingText = "";
      const appendThinking = (turn: number, delta: string) => {
        if (!delta) return;
        thinkingText += delta;
        question.onThinking?.(delta);
        emit({ type: "thinking_delta", timestamp: Date.now(), turn, delta });
      };

      /**
       * Sends one request of a turn, and recovers from a context overflow. `nudgeNote`: a note added
       * after the messages. `thinkingOff`: the request asks for no thinking (a nudge after an empty
       * reply).
       *
       * Thinking is counted as it streams. On an adapter that switches thinking off, thinking that
       * spends its budget or starts repeating itself is stopped, and the answer step follows: the same
       * request again, with thinking off, once. With any other adapter, and for a request that
       * already asked for no thinking, only a loop is stopped, and the request ends with no text: sent
       * again, the model would only think again. (An adapter that could not stop and returns a whole
       * answer all the same keeps it.) A reply whose text starts repeating itself is stopped and cut to
       * its first copy. A stop is never an error, and an abort of the question is never a stop.
       */
      const sendWithRecovery = async (
        turn: number,
        phase: "tools" | "final",
        currentMessages: ModelMessage[],
        nudgeNote?: string,
        thinkingOff = false,
      ): Promise<{ reply: ModelReply; snapshot: BudgetSnapshot }> => {
        let attemptMsgs = currentMessages;
        let recoveries = 0;
        // Set once thinking was stopped: the request is sent again, with thinking off.
        let inAnswerStep = false;
        const withNudge = (messages: ModelMessage[]): ModelMessage[] =>
          nudgeNote ? [...messages, { role: "user", parts: [{ text: nudgeNote }] }] : messages;

        while (true) {
          const noThinking = thinkingOff || inAnswerStep;
          let masked = maskRounds(attemptMsgs, keepFullRounds, standInOf);
          let sendMessages = withNudge(masked.messages);
          let built = buildSnapshot(turn, sendMessages, phase, noThinking);

          // Pre-send guard: the request leaves the answer its room. Older rounds become stand-ins
          // first; the newest round, which the model just asked for, is cut down before it is dropped.
          const remask = () => {
            masked = maskRounds(attemptMsgs, keepFullRounds, standInOf);
            sendMessages = withNudge(masked.messages);
            built = buildSnapshot(turn, sendMessages, phase, noThinking);
          };
          while (built.totalSentTokens > requestTokens && keepFullRounds > 1) {
            keepFullRounds -= 1;
            remask();
          }
          if (built.totalSentTokens > requestTokens) {
            const shrunk = shrinkActiveRoundResults(attemptMsgs, shrinkOf);
            if (shrunk.changed) {
              attemptMsgs = shrunk.messages;
              remask();
            }
          }
          while (built.totalSentTokens > requestTokens && keepFullRounds > 0) {
            keepFullRounds -= 1;
            remask();
          }
          const { snapshot, totalSentTokens, outputTokens, thinkingBudgetTokens } = built;

          if (masked.roundsMasked > 0) {
            emit({
              type: "masking_applied",
              timestamp: Date.now(),
              turn,
              roundsMasked: masked.roundsMasked,
              tokensFreed: masked.tokensFreed,
              keepFullRounds,
            });
          }

          emit({ type: "token_budget", timestamp: Date.now(), snapshot });

          // A request with no thinking budget asks for none. A model that thinks all the same is not
          // stopped for it (the switch did not work, and sent again it would think again): only a
          // loop stops it. A request that asks for thinking is held to its budget, and takes the
          // answer step after a stop, only on an adapter that switches thinking off.
          const wantsThinking = thinkingBudgetTokens > 0;
          const takesAnswerStep = wantsThinking && switchesThinkingOff;
          const request: ModelRequest = {
            system,
            messages: sendMessages,
            tools: needTools ? declarations : undefined,
            toolChoice: needTools ? (phase === "final" ? "none" : "auto") : undefined,
            maxOutputTokens: outputTokens,
            ...(wantsThinking ? {} : { thinking: "off" as const }),
          };

          // The request's own signal. An abort of the question aborts it; so does a stop, which the
          // adapter sees as an abort (WebLLM then interrupts the generation). withRetry gets it too,
          // so a stopped request is never sent again.
          const controller = new AbortController();
          const relay = () => controller.abort(signal?.reason);
          if (signal?.aborted) relay();
          else signal?.addEventListener("abort", relay, { once: true });
          let stop: Stop | undefined;
          const stopWith = (reason: Stop) => {
            if (stop || signal?.aborted) return;
            stop = reason;
            controller.abort(new DOMException("The harness stopped the reply.", "AbortError"));
          };

          let pendingStream = "";
          let sawToolTag = false;
          let streamedThinkingThisTurn = false;
          // The thinking and the text of the attempt so far, and their lengths at the last loop check.
          let thinkingSoFar = "";
          let thinkingChecked = 0;
          let textSoFar = "";
          let textChecked = 0;
          const emitStreamChunk = (chunk: string) => {
            if (!chunk) return;
            question.onText?.(chunk);
            emit({ type: "text_delta", timestamp: Date.now(), turn, delta: chunk });
          };

          // After a stop, the adapter may still call a hook before it ends: the call is ignored.
          const hooksOfRequest: SendHooks = {
            signal: controller.signal,
            onThinking: (delta) => {
              if (!delta || stop) return;
              streamedThinkingThisTurn = true;
              appendThinking(turn, delta);
              thinkingSoFar += delta;
              const thinkingTokens = () => Math.ceil(estimateTokens(thinkingSoFar) * tokenScale);
              if (takesAnswerStep) {
                const spent = thinkingTokens();
                if (spent > thinkingBudgetTokens) {
                  stopWith({ kind: "thinking", reason: "budget", thinkingTokens: spent, budgetTokens: thinkingBudgetTokens });
                  return;
                }
              }
              if (thinkingSoFar.length - thinkingChecked >= LOOP_CHECK_CHARACTERS) {
                thinkingChecked = thinkingSoFar.length;
                if (detectRepetition(thinkingSoFar)) {
                  stopWith({ kind: "thinking", reason: "loop", thinkingTokens: thinkingTokens(), budgetTokens: thinkingBudgetTokens });
                }
              }
            },
            onText: (delta) => {
              if (!delta || stop) return;
              // Every piece counts for the loop check, the ones held back after a tool tag too.
              textSoFar += delta;
              if (textSoFar.length - textChecked >= LOOP_CHECK_CHARACTERS) {
                textChecked = textSoFar.length;
                if (detectRepetition(textSoFar)) stopWith({ kind: "text" });
                if (stop) return;
              }
              if (phase === "final") {
                emitStreamChunk(delta);
                return;
              }
              if (sawToolTag) return;
              pendingStream += delta;
              const lower = pendingStream.toLowerCase();
              const tagIdx = lower.indexOf("<tool_call");
              if (tagIdx !== -1) {
                emitStreamChunk(pendingStream.slice(0, tagIdx));
                pendingStream = "";
                sawToolTag = true;
                return;
              }
              const lastLt = lower.lastIndexOf("<");
              if (
                lastLt !== -1 &&
                lower.length - lastLt < 10 &&
                "<tool_call".startsWith(lower.slice(lastLt))
              ) {
                emitStreamChunk(pendingStream.slice(0, lastLt));
                pendingStream = pendingStream.slice(lastLt);
                return;
              }
              emitStreamChunk(pendingStream);
              pendingStream = "";
            },
            // The adapter re-reports the text it streamed as thinking (`text` is all of it since the
            // attempt began, or since its last retraction): it is no longer the reply's text, and
            // nothing of it is held back.
            onTextRetract: (text) => {
              if (stop) return;
              textSoFar = textSoFar.startsWith(text) ? textSoFar.slice(text.length) : "";
              textChecked = textSoFar.length;
              pendingStream = "";
              sawToolTag = false;
            },
          };

          let reply: ModelReply;
          try {
            reply = await withRetry(
              () => {
                // Every attempt streams its reply from the start: forget what a failed attempt held
                // back (a partial "<tool") and whether it reached a tool tag, or the retried reply's
                // text would be dropped or prefixed with stale characters. Its thinking and text
                // start again too.
                pendingStream = "";
                sawToolTag = false;
                thinkingSoFar = "";
                thinkingChecked = 0;
                textSoFar = "";
                textChecked = 0;
                return model.send(request, hooksOfRequest);
              },
              { signal: controller.signal },
            );
          } catch (err) {
            if (signal?.aborted) {
              // After a stop the adapter threw the stop's reason: the question's own reason is thrown.
              if (stop) signal.throwIfAborted();
              throw err;
            }
            if (!stop) {
              const errInfo = modelErrorOf(err);
              if (errInfo?.kind === "context_overflow" && recoveries < 2) {
                recoveries++;
                if (keepFullRounds > 0) {
                  keepFullRounds = keepFullRounds > 1 ? 1 : 0;
                  emit({
                    type: "overflow_recovery",
                    timestamp: Date.now(),
                    turn,
                    strategy: "mask_rounds",
                    details: `Context overflow: reduced keepFullRounds to ${keepFullRounds} and re-masked history.`,
                    newKeepFullRounds: keepFullRounds,
                  });
                  continue;
                }
                const shrunk = shrinkActiveRoundResults(attemptMsgs, shrinkOf);
                if (shrunk.changed) {
                  attemptMsgs = shrunk.messages;
                  emit({
                    type: "overflow_recovery",
                    timestamp: Date.now(),
                    turn,
                    strategy: "shrink_results",
                    details: "Context overflow: halved active tool result payloads.",
                  });
                  continue;
                }
              }
              throw err;
            }
            // Stopped, and the adapter threw on its aborted signal: an ended request, not an error.
            reply = { text: "", calls: [] };
          } finally {
            signal?.removeEventListener("abort", relay);
          }

          // An abort of the question after a stop still ends the question.
          if (stop) signal?.throwIfAborted();
          // An adapter that could not stop (its reply came whole, the thinking reported with it at the
          // end) brought its answer all the same: it is kept. Its text was not streamed after the
          // stop, so it is checked for a loop here.
          if (stop?.kind === "thinking" && reply.finish !== "cut" && (reply.text.trim() !== "" || reply.calls.length > 0)) {
            textSoFar = reply.text;
            stop = detectRepetition(reply.text) ? { kind: "text" } : undefined;
          }
          if (!stop && phase === "tools" && !sawToolTag && pendingStream) {
            emitStreamChunk(pendingStream);
            pendingStream = "";
          }
          if (!streamedThinkingThisTurn && reply.thinking) {
            appendThinking(turn, reply.thinking);
          }
          // A stopped request counts as a request too.
          recordUsage(totalSentTokens, reply);
          if (reply.usage?.inputTokens) snapshot.reportedInputTokens = reply.usage.inputTokens;
          budgetSnapshots.push(snapshot);
          if (!stop) return { reply, snapshot };

          if (stop.kind === "text") {
            const text = trimRepeatedTail(textSoFar);
            emit({ type: "answer_stopped", timestamp: Date.now(), turn, reason: "loop", keptCharacters: text.length });
            // A question aborted meanwhile (a listener of the event above) ends here.
            signal?.throwIfAborted();
            return { reply: { text, calls: [], finish: "cut", finishReason: "loop" }, snapshot };
          }
          emit({
            type: "thinking_stopped",
            timestamp: Date.now(),
            turn,
            reason: stop.reason,
            thinkingTokens: stop.thinkingTokens,
            budgetTokens: stop.budgetTokens,
            answerStep: takesAnswerStep,
          });
          // A question aborted meanwhile (a listener of the event above) ends here: no answer step,
          // and no nudge after it.
          signal?.throwIfAborted();
          // The answer step: the same request with thinking off. A request that asked for none (a
          // nudge, a tight request, the answer step itself) would only be sent the same way again,
          // and an adapter that cannot switch thinking off would leave the model thinking again: the
          // request ends with no text, and the loop goes on as after an empty reply.
          if (takesAnswerStep) {
            inAnswerStep = true;
            continue;
          }
          return { reply: { text: "", calls: [], finish: "cut", finishReason: "thinking_stopped" }, snapshot };
        }
      };

      let finalText = "";
      let finalFinishReason: string | undefined;
      let turnsUsed = 0;
      let nudgeUsed = false;

      const loopResult = (answered: boolean): HarnessResult => {
        const lastSnap = budgetSnapshots.at(-1);
        return {
          text: finalText,
          ...(thinkingText ? { thinking: thinkingText } : {}),
          answered,
          turns: turnsUsed,
          finishReason: finalFinishReason,
          usage: usageTotals,
          toolTurns,
          steps,
          budgetSnapshots,
          events,
          finalSentTokens: lastSnap?.totalSentTokens ?? 0,
          tokenScale,
        };
      };

      try {
        for (let turn = 1; turn <= maxTurns; turn++) {
          signal?.throwIfAborted();
          turnsUsed = turn;
          const isLastTurn = turn === maxTurns || !needTools;
          const phase: "tools" | "final" = isLastTurn ? "final" : "tools";

          emit({ type: "turn_start", timestamp: Date.now(), turn, maxTurns, phase });

          if (phase === "final" && needTools && workingMessages.at(-1)?.role === "tools") {
            workingMessages.push({ role: "user", parts: [{ text: notes.finalAnswer }] });
          }

          const madeFirstCalls = turn === 1 && phase === "tools" && firstCalls.length > 0;
          let { reply } = madeFirstCalls
            ? { reply: { text: "", calls: firstCalls } as ModelReply }
            : await sendWithRecovery(turn, phase, workingMessages);
          let parsed = parseToolCallsFromText(reply.text, reply.calls);

          // Empty or malformed turn 1-retry nudge
          if (phase === "tools" && !nudgeUsed) {
            const hasProblem = parsed.calls.some((c) => c.problem);
            if ((reply.finish === "malformed_call" || hasProblem) && parsed.calls.every((c) => c.problem)) {
              nudgeUsed = true;
              emit({ type: "nudge_retry", timestamp: Date.now(), turn, reason: "malformed_call", attempt: 1 });
              ({ reply } = await sendWithRecovery(turn, phase, workingMessages, notes.malformedCall));
              parsed = parseToolCallsFromText(reply.text, reply.calls);
            } else if (parsed.calls.length === 0 && !parsed.cleanedText.trim()) {
              // The retry after an empty reply asks for no thinking: the model often spent its
              // output thinking.
              nudgeUsed = true;
              emit({ type: "nudge_retry", timestamp: Date.now(), turn, reason: "empty", attempt: 1 });
              ({ reply } = await sendWithRecovery(turn, phase, workingMessages, notes.emptyReply, true));
              parsed = parseToolCallsFromText(reply.text, reply.calls);
            }
          }

          if (phase === "final") {
            if (!parsed.cleanedText.trim() && !nudgeUsed) {
              nudgeUsed = true;
              emit({ type: "nudge_retry", timestamp: Date.now(), turn, reason: "no_text", attempt: 1 });
              ({ reply } = await sendWithRecovery(turn, "final", workingMessages, notes.noAnswerText, true));
              parsed = parseToolCallsFromText(reply.text, reply.calls);
            } else if (parsed.cleanedText && reply.text) {
              // If streaming wasn't triggered inside sendWithRecovery (e.g., adapter didn't stream), emit delta once
              const alreadyEmitted = events.some((e) => e.type === "text_delta" && e.turn === turn);
              if (!alreadyEmitted) {
                question.onText?.(parsed.cleanedText);
                emit({ type: "text_delta", timestamp: Date.now(), turn, delta: parsed.cleanedText });
              }
            }
            finalText = parsed.cleanedText || reply.text;
            finalFinishReason = reply.finishReason;
            break;
          }

          // If model chose to answer directly without tool calls
          if (parsed.calls.length === 0) {
            finalText = parsed.cleanedText || reply.text;
            finalFinishReason = reply.finishReason;
            const alreadyEmitted = events.some((e) => e.type === "text_delta" && e.turn === turn);
            if (finalText && !alreadyEmitted) {
              question.onText?.(finalText);
              emit({ type: "text_delta", timestamp: Date.now(), turn, delta: finalText });
            }
            break;
          }

          // Execute tool calls. The plugins' first calls all run: callsPerTurn holds the model's replies.
          const callsToRun = madeFirstCalls ? parsed.calls : parsed.calls.slice(0, callsPerTurn);
          const overflowCalls = madeFirstCalls ? [] : parsed.calls.slice(callsPerTurn);
          const roundAnswers: ToolAnswer[] = [];
          const turnCallsLog: ToolTurn["calls"] = [];

          for (let i = 0; i < callsToRun.length; i++) {
            const call = callsToRun[i]!;
            const callId = call.id ?? `call_${turn}_${i + 1}`;
            const tool = toolsByName.get(call.name);
            // A template, as the seed: a model can send a name that is not a string.
            const describe = stepLine(tool?.describe ? tool.describe(call.args) : `${call.name}`);
            emit({
              type: "tool_call_start",
              timestamp: Date.now(),
              turn,
              callId,
              name: call.name,
              args: call.args,
              describe,
              ...(call.repaired ? { repaired: true } : {}),
            });

            const startedAt = Date.now();
            let result: ToolResult;
            let deduped = false;
            let sameAsToolTurn: number | undefined;

            if (call.problem) {
              result = { error: call.problem };
            } else {
              // Repeated-call pointer, by the tool's own rule, and only to a round the model still
              // sees in full: an older round is a stand-in, which asks the model to read again.
              let pointer: ToolResult | undefined;
              if (tool?.alreadyShown) {
                for (const prev of executedHistory) {
                  if (toolTurns.length + 1 - prev.turn >= keepFullRounds) continue;
                  const ptr = tool.alreadyShown(call, prev);
                  if (ptr) {
                    pointer = { ...ptr, same_as_tool_turn: prev.turn };
                    sameAsToolTurn = prev.turn;
                    deduped = true;
                    break;
                  }
                }
              }

              if (pointer) {
                result = pointer;
              } else {
                try {
                  // An unknown name is answered after one microtask turn too, as a tool's promise is.
                  result = await (tool
                    ? tool.execute(call.args, { signal, sources })
                    : Promise.resolve({ error: `Unknown tool: ${call.name}` }));
                } catch (err) {
                  result = { error: safeErrorMessage(err) };
                }
                // Consecutive-error hints, for failures the tool gives a kind
                if (typeof result.error === "string") {
                  const failure = tool?.repeatedFailure?.(call);
                  const kind = failure?.kind;
                  if (failure && kind && kind === lastFailKind) {
                    consecutiveFailures++;
                    if (consecutiveFailures >= 2) {
                      result = { ...result, hint: failure.hint };
                    }
                  } else {
                    lastFailKind = kind;
                    consecutiveFailures = kind ? 1 : 0;
                  }
                } else {
                  lastFailKind = undefined;
                  consecutiveFailures = 0;
                }
              }
            }

            const durationMs = Math.max(0, Date.now() - startedAt);
            const serialized = JSON.stringify(result);
            const resultChars = serialized.length;
            const resultTokens = estimateTokens(serialized);
            const summary = tool?.summarize
              ? tool.summarize(result)
              : typeof result.error === "string"
                ? `failed: ${result.error}`
                : "ok";

            if (!deduped) {
              executedHistory.push({ turn: toolTurns.length + 1, call, result });
            }

            for (const h of hooks) h.afterToolCall?.(call, result);

            const step: ToolStepRecord = {
              id: callId,
              turn,
              name: call.name,
              args: call.args,
              describe,
              summary,
              startedAt,
              durationMs,
              resultChars,
              resultTokens,
              ...(deduped ? { deduped: true, sameAsToolTurn } : {}),
              ...(call.repaired ? { repaired: true } : {}),
              ...(typeof result.error === "string" ? { error: result.error } : {}),
              result,
            };
            steps.push(step);
            emit({ type: "tool_call_end", timestamp: Date.now(), step });

            roundAnswers.push({ call, result });
            turnCallsLog.push({
              ...call,
              result,
              ...(deduped ? { deduped: true } : {}),
            });
          }

          for (const extraCall of overflowCalls) {
            const errRes = { error: `Too many tool calls in one turn (limit ${callsPerTurn}). Retry next turn.` };
            roundAnswers.push({ call: extraCall, result: errRes });
            turnCallsLog.push({ ...extraCall, result: errRes });
          }

          const round: ModelToolRound = {
            role: "tools",
            calls: parsed.calls,
            answers: roundAnswers,
            ...(reply.raw !== undefined ? { raw: reply.raw } : {}),
          };
          workingMessages.push(round);
          toolTurns.push({ role: "tools", calls: turnCallsLog });
          for (const h of hooks) h.afterToolRound?.();
        }
      } catch (err) {
        const message = safeErrorMessage(err);
        const kind = modelErrorOf(err)?.kind;
        let partial = loopResult(false);
        for (const h of hooks) {
          if (h.result) partial = h.result(partial, true);
        }
        emit({ type: "error", timestamp: Date.now(), message, kind, partial });
        if (toolTurns.length > 0 && kind !== undefined) {
          // Tools already ran: return the partial result so their work is not lost.
          return partial;
        }
        throw err;
      }

      let result = loopResult(finalText.trim().length > 0);
      for (const h of hooks) {
        if (h.result) result = h.result(result, false);
      }
      emit({ type: "complete", timestamp: Date.now(), result });
      return result;
    },
  };
}
