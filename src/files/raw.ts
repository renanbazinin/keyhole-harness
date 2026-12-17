import {
  REPLY_TOKENS,
  calibratedTokenScale,
  estimateMessageTokens,
  estimateSystemTokens,
  estimateToolCallTokens,
  estimateToolResultTokens,
  startingTokenScale,
  toInitialMessages,
} from "../core/harness.js";
import { modelErrorOf, safeErrorMessage, withRetry } from "../core/errors.js";
import { detectLanguageDirective } from "../core/language.js";
import { sliceWhole } from "../core/text-utils.js";
import { estimateTokens } from "../core/tokens.js";
import type { ModelMessage, ModelReply, ModelTextMessage, ModelUsage, ToolStepRecord, ToolTurn } from "../core/types.js";
import { resolveBudget } from "./budget.js";
import { checkCitations } from "./citations.js";
import { withTableProfiles } from "./ingest.js";
import { mergeRanges } from "./masking.js";
import { planDocuments } from "./plan.js";
import type {
  AskOptions,
  AskResult,
  CoverageMap,
  Evidence,
  HarnessEvent,
  StoredDocument,
  TurnBudgetSnapshot,
} from "./types.js";

/**
 * `bypassHarness`: the raw-truncation comparison mode. No tools and no loop: the start of each file's
 * text goes in front of the first user message, cut to what the window leaves, and the model answers
 * once. Not the core loop; it shares only the message check, the token estimates and the language rule.
 */
export async function askRaw(options: AskOptions): Promise<AskResult> {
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
    if (doc) docs.push(withTableProfiles(doc));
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
  // The chat's text messages, and the opening of the reply that the chat format adds to the request.
  const historyBaseTokens =
    baseMessages.filter((m) => m.role !== "tools").reduce((sum, m) => sum + estimateMessageTokens(m), 0) +
    REPLY_TOKENS;
  // The chat's tool rounds, sent as they are: as the adapter writes them, and the stand-ins apart.
  let toolRoundsBaseTokens = 0;
  let standInsBaseTokens = 0;
  for (const m of baseMessages) {
    if (m.role !== "tools") continue;
    m.calls.forEach((c, i) => (toolRoundsBaseTokens += estimateToolCallTokens(c, i, model.capabilities)));
    m.answers.forEach((a, i) => {
      const tok = estimateToolResultTokens(a.call, a.result, i, model.capabilities);
      if (a.result.dropped === true) standInsBaseTokens += tok;
      else toolRoundsBaseTokens += tok;
    });
  }
  const rawDocumentsTokens = plan.totalDocumentTokens;

  const usageTotals: ModelUsage & { requests: number } = {
    requests: 0,
    inputTokens: 0,
    cachedInputTokens: 0,
    outputTokens: 0,
    thoughtTokens: 0,
  };
  let tokenScale = startingTokenScale(options.tokenScale, model);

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
      tokenScale = calibratedTokenScale(tokenScale, estimatedSentTokens, reply.usage.inputTokens);
    }
  };

  const rawSystem = [
    options.system?.trim() || "Answer the user's question based on the attached document text.",
    languageDirective,
  ]
    .filter(Boolean)
    .join("\n\n");
  const systemTokens = Math.ceil(estimateSystemTokens(rawSystem) * tokenScale);
  const historyTokens = Math.ceil(historyBaseTokens * tokenScale);
  const activeToolsTokens = Math.ceil(toolRoundsBaseTokens * tokenScale);
  const standInsTokens = Math.ceil(standInsBaseTokens * tokenScale);
  const chatTokens = historyTokens + activeToolsTokens + standInsTokens;
  const availableDocTokens = Math.max(256, budget.contextTokens - budget.reservedTokens - systemTokens - chatTokens);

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

  const totalSentTokens = systemTokens + usedDocTokens + chatTokens;
  const rawBaseline = rawDocumentsTokens + systemTokens + chatTokens;
  const snapshot: TurnBudgetSnapshot = {
    turn: 1,
    contextTokens: budget.contextTokens,
    systemTokens,
    inlineDocsTokens: usedDocTokens,
    docCardsTokens: 0,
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
