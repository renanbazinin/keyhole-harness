import { modelErrorOf, safeErrorMessage, withRetry } from "./errors.js";
import { detectLanguageDirective } from "./language.js";
import { defaultStandIn, maskRounds, plainCut } from "./masking.js";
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
  ModelMessage,
  ModelReply,
  ModelTextMessage,
  ModelToolRound,
  ModelUsage,
  PluginEvent,
  Question,
  QuestionContext,
  QuestionHooks,
  ToolAnswer,
  ToolCall,
  ToolDefinition,
  ToolResult,
  ToolStepRecord,
  ToolTurn,
} from "./types.js";

const DEFAULT_MAX_TURNS = 8;
const DEFAULT_CALLS_PER_TURN = 8;
const DEFAULT_KEEP_FULL_ROUNDS = 2;
const DEFAULT_CONTEXT_TOKENS = 8_192;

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

export function estimateMessageTokens(msg: ModelMessage): number {
  if (msg.role === "tools") {
    let tok = 0;
    for (const c of msg.calls) tok += estimateTokens(`${c.name}${JSON.stringify(c.args)}`) + 8;
    for (const a of msg.answers) tok += estimateTokens(JSON.stringify(a.result)) + 8;
    return tok;
  }
  let tok = 0;
  for (const p of msg.parts) tok += estimateTokens(p.text) + 4;
  return tok;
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

/**
 * The loop for small models: one question at a time, every request kept inside the model's window.
 * - Resilient small-LLM tool-call parsing & 1-retry empty/malformed nudges
 * - Repeated-call pointers (`same_as_tool_turn`) & consecutive-error hints, by the tools' own rules
 * - Deterministic stand-ins for old tool rounds (`keepFullRounds`, default 2)
 * - Provider usage EMA token-scale calibration & context-overflow shrink-and-retry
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
      // Room kept free for the answer: a request that fills the window leaves the model nothing to
      // write with, and its answer is cut off. An eighth of the window, at least 512 tokens (about 380
      // words) and at most 2,048, but never more than a quarter of it: in 4,096 tokens, 512.
      const answerRoom = Math.min(Math.floor(contextTokens / 4), 2_048, Math.max(512, Math.floor(contextTokens / 8)));
      const requestTokens = contextTokens - answerRoom;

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

      // The plugins start the question. Only a promise is awaited.
      const context: QuestionContext = {
        model,
        contextTokens,
        userText: latestUserText,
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
      const historyBaseTokens = baseMessages
        .filter((m) => m.role !== "tools")
        .reduce((sum, m) => sum + estimateMessageTokens(m), 0);

      let tokenScale =
        model.capabilities.tokenScale && model.capabilities.tokenScale > 0
          ? model.capabilities.tokenScale
          : 1;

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
          const reported = reply.usage.inputTokens;
          if (typeof reported === "number" && reported > 0 && estimatedSentTokens > 0) {
            const rawEstimate = estimatedSentTokens / tokenScale;
            if (rawEstimate > 0) {
              const observedRatio = Math.max(0.5, Math.min(2.5, reported / rawEstimate));
              tokenScale = Math.round((0.7 * tokenScale + 0.3 * observedRatio) * 1000) / 1000;
            }
          }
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

      const systemTokensBase = estimateTokens(system);
      const blockTokensBases = firstUserBlocks.map((text) => estimateTokens(text));

      // The tools of every plugin, in plugin order. The later definition of a name wins.
      const tools = hooks.flatMap((h) => h.tools ?? []);
      const declarations = tools.filter((t) => !t.hidden).map((t) => t.declaration);
      const toolsByName = new Map<string, ToolDefinition>();
      for (const tool of tools) toolsByName.set(tool.declaration.name, tool);
      const sources = hooks.find((h) => h.sources)?.sources;

      const maxTurns = Math.max(1, Math.trunc(config.maxTurns ?? DEFAULT_MAX_TURNS));
      const callsPerTurn = Math.max(1, Math.trunc(config.callsPerTurn ?? DEFAULT_CALLS_PER_TURN));
      let keepFullRounds = Math.max(0, Math.trunc(config.keepFullRounds ?? DEFAULT_KEEP_FULL_ROUNDS));

      const needTools = declarations.length > 0;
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

      const buildSnapshot = (
        turn: number,
        maskedMsgs: readonly ModelMessage[],
      ): { snapshot: BudgetSnapshot; totalSentTokens: number } => {
        const systemTokens = Math.ceil(systemTokensBase * tokenScale);
        let blocksTokens = 0;
        for (const base of blockTokensBases) blocksTokens += Math.ceil(base * tokenScale);
        const historyTokens = Math.ceil(historyBaseTokens * tokenScale);

        let activeToolsTokens = 0;
        let standInsTokens = 0;
        for (const m of maskedMsgs) {
          if (m.role !== "tools") continue;
          for (const c of m.calls) {
            activeToolsTokens += Math.ceil((estimateTokens(`${c.name}${JSON.stringify(c.args)}`) + 8) * tokenScale);
          }
          for (const a of m.answers) {
            const tok = Math.ceil((estimateTokens(JSON.stringify(a.result)) + 8) * tokenScale);
            if (a.result.dropped === true) standInsTokens += tok;
            else activeToolsTokens += tok;
          }
        }

        const totalSentTokens = systemTokens + blocksTokens + historyTokens + activeToolsTokens + standInsTokens;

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
        };
        for (const h of hooks) {
          if (h.snapshot) snapshot = h.snapshot(snapshot);
        }
        return { snapshot, totalSentTokens };
      };

      let thinkingText = "";
      const appendThinking = (turn: number, delta: string) => {
        if (!delta) return;
        thinkingText += delta;
        question.onThinking?.(delta);
        emit({ type: "thinking_delta", timestamp: Date.now(), turn, delta });
      };

      const sendWithRecovery = async (
        turn: number,
        phase: "tools" | "final",
        currentMessages: ModelMessage[],
        nudgeNote?: string,
      ): Promise<{ reply: ModelReply; snapshot: BudgetSnapshot }> => {
        let attemptMsgs = currentMessages;
        let recoveries = 0;

        while (true) {
          let masked = maskRounds(attemptMsgs, keepFullRounds, standInOf);
          let built = buildSnapshot(turn, masked.messages);

          // Pre-send guard: the request leaves the answer its room. Older rounds become stand-ins
          // first; the newest round, which the model just asked for, is cut down before it is dropped.
          const remask = () => {
            masked = maskRounds(attemptMsgs, keepFullRounds, standInOf);
            built = buildSnapshot(turn, masked.messages);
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
          const { snapshot, totalSentTokens } = built;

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

          const sendMessages: ModelMessage[] = nudgeNote
            ? [...masked.messages, { role: "user", parts: [{ text: nudgeNote }] }]
            : masked.messages;

          emit({ type: "token_budget", timestamp: Date.now(), snapshot });

          let pendingStream = "";
          let sawToolTag = false;
          let streamedThinkingThisTurn = false;
          const emitStreamChunk = (chunk: string) => {
            if (!chunk) return;
            question.onText?.(chunk);
            emit({ type: "text_delta", timestamp: Date.now(), turn, delta: chunk });
          };

          try {
            const reply = await withRetry(
              () => {
                // Every attempt streams its reply from the start: forget what a failed attempt held
                // back (a partial "<tool") and whether it reached a tool tag, or the retried reply's
                // text would be dropped or prefixed with stale characters.
                pendingStream = "";
                sawToolTag = false;
                return model.send(
                  {
                    system,
                    messages: sendMessages,
                    tools: needTools ? declarations : undefined,
                    toolChoice: needTools ? (phase === "final" ? "none" : "auto") : undefined,
                  },
                  {
                    signal,
                    onThinking: (delta) => {
                      if (!delta) return;
                      streamedThinkingThisTurn = true;
                      appendThinking(turn, delta);
                    },
                    onText: (delta) => {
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
                  },
                );
              },
              { signal },
            );
            if (phase === "tools" && !sawToolTag && pendingStream) {
              emitStreamChunk(pendingStream);
              pendingStream = "";
            }
            if (!streamedThinkingThisTurn && reply.thinking) {
              appendThinking(turn, reply.thinking);
            }
            recordUsage(totalSentTokens, reply);
            if (reply.usage?.inputTokens) snapshot.reportedInputTokens = reply.usage.inputTokens;
            budgetSnapshots.push(snapshot);
            return { reply, snapshot };
          } catch (err) {
            if (signal?.aborted) throw err;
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

          let { reply } =
            turn === 1 && phase === "tools" && firstCalls.length > 0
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
              nudgeUsed = true;
              emit({ type: "nudge_retry", timestamp: Date.now(), turn, reason: "empty", attempt: 1 });
              ({ reply } = await sendWithRecovery(turn, phase, workingMessages, notes.emptyReply));
              parsed = parseToolCallsFromText(reply.text, reply.calls);
            }
          }

          if (phase === "final") {
            if (!parsed.cleanedText.trim() && !nudgeUsed) {
              nudgeUsed = true;
              emit({ type: "nudge_retry", timestamp: Date.now(), turn, reason: "no_text", attempt: 1 });
              ({ reply } = await sendWithRecovery(turn, "final", workingMessages, notes.noAnswerText));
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

          // Execute tool calls
          const callsToRun = parsed.calls.slice(0, callsPerTurn);
          const overflowCalls = parsed.calls.slice(callsPerTurn);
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
