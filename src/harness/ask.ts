import { resolveBudget } from "./budget.js";
import { checkCitations } from "./citations.js";
import { modelErrorOf, safeErrorMessage, withRetry } from "./errors.js";
import { evidenceOf, maskToolRounds, mergeRanges } from "./masking.js";
import { canBeReadWhole, planDocuments, renderToolGuide, TABLE_FORMATS } from "./plan.js";
import { estimateTokens } from "./tokens.js";
import { parseToolCallsFromText } from "./tool-parser.js";
import {
  alreadyShown,
  createDocumentTools,
  failureKind,
  fitAnswer,
  repeatedFailureHint,
  TOOL_NAMES,
  toolResultSummary,
} from "./tools.js";
import { sliceWhole } from "./text-utils.js";
import type {
  AskOptions,
  AskResult,
  ChatMessage,
  CitationReport,
  CoverageMap,
  Evidence,
  HarnessEvent,
  ModelMessage,
  ModelReply,
  ModelTextMessage,
  ModelToolRound,
  ModelUsage,
  StoredDocument,
  ToolAnswer,
  ToolCall,
  ToolResult,
  ToolStepRecord,
  ToolTurn,
  TurnBudgetSnapshot,
} from "./types.js";

const DEFAULT_MAX_TURNS = 8;
const DEFAULT_CALLS_PER_TURN = 8;
const DEFAULT_KEEP_FULL_ROUNDS = 2;

const FINAL_ANSWER_REQUEST =
  "Stop calling tools. Write your final answer now using only the evidence gathered above, citing lines like (filename L123). Say plainly what could not be found.";

const EMPTY_TURN_NUDGE =
  "Your previous reply was empty. Either call a document tool to inspect the files, or answer directly from the context.";

const MALFORMED_TURN_NUDGE =
  "Your previous tool call was malformed or incomplete. Call a tool using valid JSON arguments matching its schema, or write your final answer.";

const NO_TEXT_FINAL_NUDGE =
  "Your previous reply contained no answer text. Write a concise, grounded answer in plain text with (filename L123) citations.";

const HEBREW_SCRIPT_RE = /[\u0590-\u05FF\uFB1D-\uFB4F]/;
const ARABIC_SCRIPT_RE = /[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFC]/;
/** Letters of Persian, Urdu and other Arabic-script languages that Arabic itself does not use. */
const NON_ARABIC_ARABIC_SCRIPT_RE = /[\u067E\u0686\u0698\u06A9\u06AF\u06CC\u0679\u0688\u0691\u06BA\u06D2]/;
const CYRILLIC_RE = /[\u0400-\u04FF]/;
/** Cyrillic letters outside the Russian alphabet (Ukrainian і ї є ґ, Belarusian ў, Serbian ј љ њ, Kazakh ә қ …). */
const NON_RUSSIAN_CYRILLIC_RE = /[\u0400\u0402-\u040F\u0450\u0452-\u04FF]/;
const LATIN_LETTER_RE = /[A-Za-z]/;
/** Chinese, Japanese kana and Korean Hangul: such messages get no rule. */
const CJK_RE = /[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]/;
/** Accented Latin letters (é, ñ, ü, ç, ł, ơ …): likely French, Spanish, German, Polish, Vietnamese … */
const ACCENTED_LATIN_RE = /[\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F\u1E00-\u1EFF]/;

/** Explicit rule naming the language, in English plus its own name. */
function namedLanguageRule(english: string, native: string): string {
  return `LANGUAGE RULE: The user's latest message is in ${english} (${native}). Reply ONLY in natural ${english} (${native}) for this turn (ignore languages used in earlier turns). Never reply in Chinese and never repeat or echo the user's message. (Inside <think>, you may think briefly in English or ${english}.)`;
}

const GENERIC_LANGUAGE_RULE =
  "LANGUAGE RULE: Reply ONLY in the language of the user's latest message for this turn (ignore languages used in earlier turns). Never reply in Chinese and never repeat or echo the user's message.";

const ENGLISH_LANGUAGE_RULE =
  "LANGUAGE RULE: The user's latest message is in English. Reply ONLY in English for this turn (ignore languages used in earlier turns). Never reply in Chinese.";

/**
 * Generates an explicit system-level language lock from the latest user turn so small
 * multilingual weights (e.g. Qwen/Gemma) do not drift into Chinese or into an earlier turn's
 * language. Checked by script, first match wins:
 *
 * - Hebrew → explicit Hebrew rule.
 * - Arabic script → explicit Arabic rule; Persian/Urdu letters → generic "same language" rule.
 * - Cyrillic → explicit Russian rule; Ukrainian/Belarusian/Serbian/… letters → generic rule.
 * - Latin letters without Chinese/Japanese/Korean → English rule; accented letters
 *   (French, Spanish, Polish, …) → generic rule.
 * - Anything else (Chinese, Japanese, Korean, empty text) → "" (no rule).
 */
export function detectLanguageDirective(text: string): string {
  const sample = text.trim();
  if (!sample) return "";
  if (HEBREW_SCRIPT_RE.test(sample)) {
    return namedLanguageRule("Hebrew", "עברית");
  }
  if (ARABIC_SCRIPT_RE.test(sample)) {
    return NON_ARABIC_ARABIC_SCRIPT_RE.test(sample) ? GENERIC_LANGUAGE_RULE : namedLanguageRule("Arabic", "العربية");
  }
  if (CYRILLIC_RE.test(sample)) {
    return NON_RUSSIAN_CYRILLIC_RE.test(sample) ? GENERIC_LANGUAGE_RULE : namedLanguageRule("Russian", "русский");
  }
  if (LATIN_LETTER_RE.test(sample) && !CJK_RE.test(sample)) {
    return ACCENTED_LATIN_RE.test(sample) ? GENERIC_LANGUAGE_RULE : ENGLISH_LANGUAGE_RULE;
  }
  return "";
}

function toInitialMessages(given: readonly ChatMessage[]): ModelMessage[] {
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

function estimateMessageTokens(msg: ModelMessage): number {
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

function shrinkActiveRoundResults(messages: ModelMessage[]): { messages: ModelMessage[]; changed: boolean } {
  let changed = false;
  const out = messages.map((msg): ModelMessage => {
    if (msg.role !== "tools") return msg;
    const newAnswers = msg.answers.map((ans) => {
      const len = JSON.stringify(ans.result).length;
      if (len <= 700 || ans.result.dropped === true) return ans;
      changed = true;
      return { call: ans.call, result: fitAnswer(ans.result, Math.max(500, Math.floor(len * 0.5))) };
    });
    return changed ? { role: "tools", calls: msg.calls, answers: newAnswers } : msg;
  });
  return { messages: out, changed };
}

/**
 * Full browser-native harness loop with:
 * - 5,000-token inline-vs-card planning & lean tool guide
 * - Resilient small-LLM tool-call parsing & 1-retry empty/malformed nudges
 * - Repeated-call pointer dedup (`same_as_tool_turn`) & consecutive-error hints
 * - Deterministic stand-in masking (`keepFullRounds`, default 2)
 * - Provider usage EMA token-scale calibration & context-overflow shrink-and-retry
 * - Live `CoverageMap`, `TurnBudgetSnapshot`, `CitationReport`, and `HarnessEvent` stream
 * - `bypassHarness` raw-truncation comparison mode
 */
export async function askWithHarness(options: AskOptions): Promise<AskResult> {
  const { store, model, documentIds, signal } = options;
  signal?.throwIfAborted();

  const events: HarnessEvent[] = [];
  const emit = (event: HarnessEvent) => {
    events.push(event);
    options.onEvent?.(event);
  };

  const budget = resolveBudget(options.budget, {
    contextTokens: model.capabilities.contextTokens,
    maxRequestBytes: model.capabilities.maxRequestBytes,
  });

  // Load requested documents
  const docs: StoredDocument[] = [];
  for (const id of new Set(documentIds)) {
    const doc = await store.get(id);
    if (doc) docs.push(doc);
  }
  const namesById: Record<string, string> = Object.fromEntries(
    docs.map((d) => [d.meta.id, d.meta.name]),
  );

  const plan = planDocuments(docs, budget);
  const bypassHarness = options.bypassHarness === true;
  emit({ type: "plan", timestamp: Date.now(), plan, bypassHarness });

  // Initialize CoverageMap
  const inlineIdSet = new Set(plan.inline.map((m) => m.id));
  const coverage: CoverageMap = {};
  for (const d of docs) {
    const isInline = !bypassHarness && inlineIdSet.has(d.meta.id);
    coverage[d.meta.id] = {
      documentId: d.meta.id,
      name: d.meta.name,
      totalLines: d.meta.lines,
      placement: isInline ? "inline" : "card",
      matchedLines: [],
      readLines: isInline && d.meta.lines > 0 ? [[1, d.meta.lines]] : [],
      citedLines: [],
    };
  }

  const baseMessages = toInitialMessages(options.messages);
  const lastUserMsg = [...baseMessages]
    .reverse()
    .find((m): m is ModelTextMessage => m.role === "user");
  const latestUserText = lastUserMsg ? lastUserMsg.parts.map((p) => p.text).join("\n") : "";
  const languageDirective = detectLanguageDirective(latestUserText);
  const historyBaseTokens = baseMessages
    .filter((m) => m.role !== "tools")
    .reduce((sum, m) => sum + estimateMessageTokens(m), 0);
  const rawDocumentsTokens = plan.totalDocumentTokens;

  const usageTotals: ModelUsage & { requests: number } = {
    requests: 0,
    inputTokens: 0,
    cachedInputTokens: 0,
    outputTokens: 0,
    thoughtTokens: 0,
  };
  let tokenScale =
    model.capabilities.tokenScale && model.capabilities.tokenScale > 0
      ? model.capabilities.tokenScale
      : 1;

  const budgetSnapshots: TurnBudgetSnapshot[] = [];
  const steps: ToolStepRecord[] = [];
  const evidence: Evidence[] = [];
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

  // --- Raw Truncation Mode (bypassHarness: true) ---
  if (bypassHarness) {
    const rawSystem = [
      options.system?.trim() || "Answer the user's question based on the attached document text.",
      languageDirective,
    ]
      .filter(Boolean)
      .join("\n\n");
    const systemTokens = Math.ceil(estimateTokens(rawSystem) * tokenScale);
    const availableDocTokens = Math.max(
      256,
      budget.contextTokens - budget.reservedTokens - systemTokens - historyBaseTokens,
    );

    const rawBlocks: string[] = [];
    let usedDocTokens = 0;
    for (const d of docs) {
      const remaining = Math.max(0, availableDocTokens - usedDocTokens);
      if (remaining <= 20) break;
      const header = `--- Raw file: ${d.meta.name} ---\n`;
      // Conservative ~3.2 chars/token truncation for raw mode
      const maxChars = Math.floor(remaining * 3.2);
      const snippet =
        d.text.length > maxChars
          ? `${sliceWhole(d.text, maxChars)}\n... [TRUNCATED: dropped ${d.text.length - maxChars} chars due to ${budget.contextTokens}-token context limit]`
          : d.text;
      const block = `${header}${snippet}`;
      rawBlocks.push(block);
      usedDocTokens += Math.ceil(estimateTokens(block) * tokenScale);
      const shownLines = snippet.split("\n").length;
      if (coverage[d.meta.id]) {
        coverage[d.meta.id]!.readLines = [[1, Math.min(d.meta.lines, shownLines)]];
      }
      evidence.push({
        tool: "raw_truncated",
        documentId: d.meta.id,
        document: d.meta.name,
        lines: [[1, Math.min(d.meta.lines, shownLines)]],
      });
    }

    const messages: ModelMessage[] = baseMessages.map((m) => ({ ...m }));
    if (rawBlocks.length > 0) {
      const firstUser = messages.find((m): m is ModelTextMessage => m.role === "user");
      if (firstUser) {
        firstUser.parts = [{ text: rawBlocks.join("\n\n") }, ...firstUser.parts];
      }
    }

    const totalSentTokens = systemTokens + usedDocTokens + historyBaseTokens;
    const rawBaseline = rawDocumentsTokens + systemTokens + historyBaseTokens;
    const snapshot: TurnBudgetSnapshot = {
      turn: 1,
      contextTokens: budget.contextTokens,
      systemTokens,
      inlineDocsTokens: usedDocTokens,
      docCardsTokens: 0,
      historyTokens: historyBaseTokens,
      activeToolsTokens: 0,
      standInsTokens: 0,
      totalSentTokens,
      freeTokens: Math.max(0, budget.contextTokens - totalSentTokens),
      rawDocumentsTokens,
      savingsPercent:
        rawBaseline > 0
          ? Math.max(0, Math.round((1 - totalSentTokens / rawBaseline) * 1000) / 10)
          : 0,
      tokenScale,
    };

    emit({ type: "turn_start", timestamp: Date.now(), turn: 1, maxTurns: 1, phase: "final" });
    emit({ type: "token_budget", timestamp: Date.now(), snapshot });
    emit({ type: "coverage_update", timestamp: Date.now(), coverage: { ...coverage } });

    let bypassThinking = "";
    try {
      const reply = await withRetry(
        () =>
          model.send(
            { system: rawSystem, messages },
            {
              signal,
              onText: (delta) => {
                options.onText?.(delta);
                emit({ type: "text_delta", timestamp: Date.now(), turn: 1, delta });
              },
              onThinking: (delta) => {
                bypassThinking += delta;
                options.onThinking?.(delta);
                emit({ type: "thinking_delta", timestamp: Date.now(), turn: 1, delta });
              },
            },
          ),
        { signal },
      );
      if (!bypassThinking && reply.thinking) {
        bypassThinking = reply.thinking;
        options.onThinking?.(reply.thinking);
        emit({ type: "thinking_delta", timestamp: Date.now(), turn: 1, delta: reply.thinking });
      }
      recordUsage(totalSentTokens, reply);
      if (reply.usage?.inputTokens) snapshot.reportedInputTokens = reply.usage.inputTokens;
      budgetSnapshots.push(snapshot);

      const citations = checkCitations(reply.text, evidence, namesById);
      for (const c of citations.citations) {
        if (c.status === "supported" && c.documentId && coverage[c.documentId]) {
          coverage[c.documentId]!.citedLines = mergeRanges([
            ...coverage[c.documentId]!.citedLines,
            [c.from, c.to],
          ]);
        }
      }
      emit({ type: "citations_verified", timestamp: Date.now(), report: citations });
      emit({ type: "coverage_update", timestamp: Date.now(), coverage: { ...coverage } });

      const result: AskResult = {
        text: reply.text,
        ...(bypassThinking ? { thinking: bypassThinking } : {}),
        answered: reply.text.trim().length > 0,
        bypassed: true,
        plan,
        budget,
        turns: 1,
        finishReason: reply.finishReason,
        usage: usageTotals,
        evidence,
        citations,
        coverage,
        toolTurns,
        steps,
        budgetSnapshots,
        events,
        rawDocumentsTokens,
        finalSentTokens: totalSentTokens,
        savingsPercent: snapshot.savingsPercent,
        tokenScale,
      };
      emit({ type: "complete", timestamp: Date.now(), result });
      return result;
    } catch (err) {
      const message = safeErrorMessage(err);
      const kind = modelErrorOf(err)?.kind;
      emit({ type: "error", timestamp: Date.now(), message, kind });
      throw err;
    }
  }

  // --- Harness ON Mode ---
  for (const meta of plan.inline) {
    evidence.push({
      tool: "inline",
      documentId: meta.id,
      document: meta.name,
      ...(meta.lines > 0 ? { lines: [[1, meta.lines]] } : {}),
      whole: true,
    });
  }
  emit({ type: "coverage_update", timestamp: Date.now(), coverage: { ...coverage } });

  const hasTables = docs.some((d) => TABLE_FORMATS.has(d.meta.format));
  const canWholeRead =
    options.wholeDocumentAnalysis !== false &&
    typeof model.generateText === "function" &&
    plan.searchable.some((m) => canBeReadWhole(m, budget));

  const toolSet = createDocumentTools({
    store,
    documentIds: docs.map((d) => d.meta.id),
    names: namesById,
    budget,
    generate: model.generateText,
    hasSearchable: plan.searchable.length > 0,
    wholeReads: options.wholeDocumentAnalysis !== false && canWholeRead,
    hasTables,
    maxWholeDocumentReads: options.limits?.wholeDocumentReads,
    extraTools: options.extraTools,
    onWholeReadUsage: (u) => {
      usageTotals.requests++;
      usageTotals.inputTokens += u.inputTokens ?? 0;
      usageTotals.cachedInputTokens += u.cachedInputTokens ?? 0;
      usageTotals.outputTokens += u.outputTokens ?? 0;
      usageTotals.thoughtTokens += u.thoughtTokens ?? 0;
    },
  });

  const defaultSystem =
    "You are a helpful, concise AI assistant. Reply in the same language as the user. For normal conversation, greetings, or general questions that do not need the attached files, reply directly without calling tools.";
  const guide = renderToolGuide(plan.searchable, {
    hasTables,
    hasWholeRead: canWholeRead,
    extraTools: options.extraTools,
  });
  const baseSystem = options.system?.trim() || defaultSystem;
  const system = [baseSystem, languageDirective, guide].filter(Boolean).join("\n\n");

  const inlineBlocksText = plan.inline.map((m) => plan.cards[m.id] ?? "").filter(Boolean).join("\n\n");
  const cardBlocksText = plan.searchable.map((m) => plan.cards[m.id] ?? "").filter(Boolean).join("\n\n");
  const allDocBlocks = [inlineBlocksText, cardBlocksText].filter(Boolean).join("\n\n");

  const workingMessages: ModelMessage[] = baseMessages.map((m) =>
    m.role === "tools" ? { ...m } : { role: m.role, parts: m.parts.map((p) => ({ text: p.text })) },
  );
  if (allDocBlocks) {
    const firstUser = workingMessages.find((m): m is ModelTextMessage => m.role === "user");
    if (firstUser) {
      firstUser.parts = [{ text: allDocBlocks }, ...firstUser.parts];
    }
  }

  const systemTokensBase = estimateTokens(system);
  const inlineDocsTokensBase = estimateTokens(inlineBlocksText);
  const docCardsTokensBase = estimateTokens(cardBlocksText);

  const maxTurns = Math.max(
    1,
    Math.trunc(options.maxTurns ?? options.limits?.toolTurns ?? DEFAULT_MAX_TURNS),
  );
  const callsPerTurn = Math.max(
    1,
    Math.trunc(options.limits?.callsPerTurn ?? DEFAULT_CALLS_PER_TURN),
  );
  let keepFullRounds = Math.max(
    0,
    Math.trunc(options.keepFullRounds ?? DEFAULT_KEEP_FULL_ROUNDS),
  );

  const needTools =
    plan.searchable.length > 0 || hasTables || (options.extraTools?.length ?? 0) > 0;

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
  ): TurnBudgetSnapshot => {
    const systemTokens = Math.ceil(systemTokensBase * tokenScale);
    const inlineDocsTokens = Math.ceil(inlineDocsTokensBase * tokenScale);
    const docCardsTokens = Math.ceil(docCardsTokensBase * tokenScale);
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

    const totalSentTokens =
      systemTokens +
      inlineDocsTokens +
      docCardsTokens +
      historyTokens +
      activeToolsTokens +
      standInsTokens;
    const rawBaseline = rawDocumentsTokens + systemTokens + historyTokens;

    return {
      turn,
      contextTokens: budget.contextTokens,
      systemTokens,
      inlineDocsTokens,
      docCardsTokens,
      historyTokens,
      activeToolsTokens,
      standInsTokens,
      totalSentTokens,
      freeTokens: Math.max(0, budget.contextTokens - totalSentTokens),
      rawDocumentsTokens,
      savingsPercent:
        rawBaseline > 0
          ? Math.max(0, Math.round((1 - totalSentTokens / rawBaseline) * 1000) / 10)
          : 0,
      tokenScale,
    };
  };

  let thinkingText = "";
  const appendThinking = (turn: number, delta: string) => {
    if (!delta) return;
    thinkingText += delta;
    options.onThinking?.(delta);
    emit({ type: "thinking_delta", timestamp: Date.now(), turn, delta });
  };

  const sendWithRecovery = async (
    turn: number,
    phase: "tools" | "final",
    currentMessages: ModelMessage[],
    nudgeNote?: string,
  ): Promise<{ reply: ModelReply; snapshot: TurnBudgetSnapshot }> => {
    let attemptMsgs = currentMessages;
    let recoveries = 0;

    while (true) {
      let masked = maskToolRounds(attemptMsgs, keepFullRounds);
      let snapshot = buildSnapshot(turn, masked.messages);

      // Proactive pre-send guard for tight 4K browser windows: step down keepFullRounds or shrink before hitting OOM/overflow
      while (snapshot.totalSentTokens > budget.contextTokens && keepFullRounds > 0) {
        keepFullRounds -= 1;
        masked = maskToolRounds(attemptMsgs, keepFullRounds);
        snapshot = buildSnapshot(turn, masked.messages);
      }
      if (snapshot.totalSentTokens > budget.contextTokens) {
        const shrunk = shrinkActiveRoundResults(attemptMsgs);
        if (shrunk.changed) {
          attemptMsgs = shrunk.messages;
          masked = maskToolRounds(attemptMsgs, keepFullRounds);
          snapshot = buildSnapshot(turn, masked.messages);
        }
      }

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
        options.onText?.(chunk);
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
                tools: needTools ? toolSet.declarations : undefined,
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
        recordUsage(snapshot.totalSentTokens, reply);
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
          const shrunk = shrinkActiveRoundResults(attemptMsgs);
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

  try {
    for (let turn = 1; turn <= maxTurns; turn++) {
      signal?.throwIfAborted();
      turnsUsed = turn;
      const isLastTurn = turn === maxTurns || !needTools;
      const phase: "tools" | "final" = isLastTurn ? "final" : "tools";

      emit({ type: "turn_start", timestamp: Date.now(), turn, maxTurns, phase });

      if (phase === "final" && needTools && workingMessages.at(-1)?.role === "tools") {
        workingMessages.push({ role: "user", parts: [{ text: FINAL_ANSWER_REQUEST }] });
      }

      let { reply } = await sendWithRecovery(turn, phase, workingMessages);
      let parsed = parseToolCallsFromText(reply.text, reply.calls);

      // Empty or malformed turn 1-retry nudge
      if (phase === "tools" && !nudgeUsed) {
        const hasProblem = parsed.calls.some((c) => c.problem);
        if ((reply.finish === "malformed_call" || hasProblem) && parsed.calls.every((c) => c.problem)) {
          nudgeUsed = true;
          emit({ type: "nudge_retry", timestamp: Date.now(), turn, reason: "malformed_call", attempt: 1 });
          ({ reply } = await sendWithRecovery(turn, phase, workingMessages, MALFORMED_TURN_NUDGE));
          parsed = parseToolCallsFromText(reply.text, reply.calls);
        } else if (parsed.calls.length === 0 && !parsed.cleanedText.trim()) {
          nudgeUsed = true;
          emit({ type: "nudge_retry", timestamp: Date.now(), turn, reason: "empty", attempt: 1 });
          ({ reply } = await sendWithRecovery(turn, phase, workingMessages, EMPTY_TURN_NUDGE));
          parsed = parseToolCallsFromText(reply.text, reply.calls);
        }
      }

      if (phase === "final") {
        if (!parsed.cleanedText.trim() && !nudgeUsed) {
          nudgeUsed = true;
          emit({ type: "nudge_retry", timestamp: Date.now(), turn, reason: "no_text", attempt: 1 });
          ({ reply } = await sendWithRecovery(turn, "final", workingMessages, NO_TEXT_FINAL_NUDGE));
          parsed = parseToolCallsFromText(reply.text, reply.calls);
        } else if (parsed.cleanedText && reply.text) {
          // If streaming wasn't triggered inside sendWithRecovery (e.g., adapter didn't stream), emit delta once
          const alreadyEmitted = events.some((e) => e.type === "text_delta" && e.turn === turn);
          if (!alreadyEmitted) {
            options.onText?.(parsed.cleanedText);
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
          options.onText?.(finalText);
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
        const describe = toolSet.describe(call.name, call.args);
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
          // Repeated-call pointer dedup
          let pointer: ToolResult | undefined;
          for (const prev of executedHistory) {
            const ptr = alreadyShown(call, prev);
            if (ptr) {
              pointer = { ...ptr, same_as_tool_turn: prev.turn };
              sameAsToolTurn = prev.turn;
              deduped = true;
              break;
            }
          }

          if (pointer) {
            result = pointer;
          } else {
            result = await toolSet.execute(call.name, call.args, {}, signal);
            // Consecutive-error hints
            if (typeof result.error === "string") {
              const kind = failureKind(call);
              if (kind && kind === lastFailKind) {
                consecutiveFailures++;
                if (consecutiveFailures >= 2) {
                  result = { ...result, hint: repeatedFailureHint(call) };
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
        const summary = toolResultSummary(result);

        if (!deduped) {
          executedHistory.push({ turn: toolTurns.length + 1, call, result });
        }

        const ev = evidenceOf(call, result);
        if (ev) {
          evidence.push(ev);
          const cov = coverage[ev.documentId];
          if (cov && ev.lines?.length) {
            if (call.name === TOOL_NAMES.search) {
              cov.matchedLines = mergeRanges([...cov.matchedLines, ...ev.lines]);
            } else {
              cov.readLines = mergeRanges([...cov.readLines, ...ev.lines]);
            }
          }
        }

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
      emit({ type: "coverage_update", timestamp: Date.now(), coverage: { ...coverage } });
    }
  } catch (err) {
    const message = safeErrorMessage(err);
    const kind = modelErrorOf(err)?.kind;
    const citations = checkCitations(finalText, evidence, namesById);
    const lastSnap = budgetSnapshots.at(-1);
    const partial: AskResult = {
      text: finalText,
      ...(thinkingText ? { thinking: thinkingText } : {}),
      answered: false,
      bypassed: false,
      plan,
      budget,
      turns: turnsUsed,
      finishReason: finalFinishReason,
      usage: usageTotals,
      evidence,
      citations,
      coverage,
      toolTurns,
      steps,
      budgetSnapshots,
      events,
      rawDocumentsTokens,
      finalSentTokens: lastSnap?.totalSentTokens ?? 0,
      savingsPercent: lastSnap?.savingsPercent ?? 0,
      tokenScale,
    };
    emit({ type: "error", timestamp: Date.now(), message, kind, partial });
    if (toolTurns.length > 0 && kind !== undefined) {
      // Per HARNESS-LESSONS M4(a): don't lose collected evidence & toolTurns if tools already ran!
      return partial;
    }
    throw err;
  }

  const citations: CitationReport = checkCitations(finalText, evidence, namesById);
  for (const c of citations.citations) {
    if (c.status === "supported" && c.documentId && coverage[c.documentId]) {
      coverage[c.documentId]!.citedLines = mergeRanges([
        ...coverage[c.documentId]!.citedLines,
        [c.from, c.to],
      ]);
    }
  }
  emit({ type: "citations_verified", timestamp: Date.now(), report: citations });
  emit({ type: "coverage_update", timestamp: Date.now(), coverage: { ...coverage } });

  const lastSnap = budgetSnapshots.at(-1);
  const result: AskResult = {
    text: finalText,
    ...(thinkingText ? { thinking: thinkingText } : {}),
    answered: finalText.trim().length > 0,
    bypassed: false,
    plan,
    budget,
    turns: turnsUsed,
    finishReason: finalFinishReason,
    usage: usageTotals,
    evidence,
    citations,
    coverage,
    toolTurns,
    steps,
    budgetSnapshots,
    events,
    rawDocumentsTokens,
    finalSentTokens: lastSnap?.totalSentTokens ?? 0,
    savingsPercent: lastSnap?.savingsPercent ?? 0,
    tokenScale,
  };
  emit({ type: "complete", timestamp: Date.now(), result });
  return result;
}
