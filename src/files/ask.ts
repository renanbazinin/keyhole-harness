import { createHarness } from "../core/harness.js";
import type { LoopNotes } from "../core/types.js";
import { resolveBudget } from "./budget.js";
import { files } from "./plugin.js";
import { askRaw } from "./raw.js";
import type { AskOptions, AskResult, HarnessEvent } from "./types.js";

const SEED_DEFAULT_SYSTEM =
  "You are a helpful, concise AI assistant. Reply in the same language as the user. For normal conversation, greetings, or general questions that do not need the attached files, reply directly without calling tools.";

const SEED_NOTES: LoopNotes = {
  finalAnswer:
    "Stop calling tools. Write your final answer now using only the evidence gathered above, citing lines like (filename L123). Say plainly what could not be found.",
  emptyReply:
    "Your previous reply was empty. Either call a document tool to inspect the files, or answer directly from the context.",
  malformedCall:
    "Your previous tool call was malformed or incomplete. Call a tool using valid JSON arguments matching its schema, or write your final answer.",
  noAnswerText:
    "Your previous reply contained no answer text. Write a concise, grounded answer in plain text with (filename L123) citations.",
};

/**
 * One question about attached files: the core loop (`createHarness`) with the file tools (`files()`).
 * - 5,000-token inline-vs-card planning & lean tool guide
 * - Live `CoverageMap`, `TurnBudgetSnapshot`, `CitationReport`, and `HarnessEvent` stream
 * - `bypassHarness` raw-truncation comparison mode
 *
 * A plain function that returns the loop's own promise: with no file attached the question runs up to
 * the first request inside the call, and a throw before the loop (an aborted signal, a refused budget)
 * is a rejection.
 */
export function askWithHarness(options: AskOptions): Promise<AskResult> {
  try {
    // First, as the seed: missing options fail with the seed's error text.
    const { store, model, documentIds, signal } = options;
    if (options.bypassHarness === true) return askRaw(options);
    signal?.throwIfAborted();
    const budget = resolveBudget(options.budget, {
      contextTokens: model.capabilities.contextTokens,
      maxRequestBytes: model.capabilities.maxRequestBytes,
    });
    const more = options.plugins ?? [];
    const harness = createHarness({
      model,
      plugins: [
        files({
          store,
          documentIds,
          budget,
          wholeDocumentAnalysis: options.wholeDocumentAnalysis,
          maxWholeDocumentReads: options.limits?.wholeDocumentReads,
          extraTools: options.extraTools,
          ...(more.length > 0 ? { sources: true } : {}),
          ...(options.skills !== undefined ? { skills: options.skills } : {}),
        }),
        ...more,
      ],
      system: options.system?.trim() || SEED_DEFAULT_SYSTEM,
      notes: SEED_NOTES,
      contextTokens: budget.contextTokens,
      maxTurns: options.maxTurns ?? options.limits?.toolTurns,
      callsPerTurn: options.limits?.callsPerTurn,
      keepFullRounds: options.keepFullRounds,
      thinkingShare: options.thinkingShare,
      tokenScale: options.tokenScale,
    });
    return harness.ask({
      messages: options.messages,
      signal,
      onText: (delta) => options.onText?.(delta),
      onThinking: (delta) => options.onThinking?.(delta),
      onEvent: (event) => options.onEvent?.(event as HarnessEvent),
    }) as Promise<AskResult>;
  } catch (error) {
    return Promise.reject(error);
  }
}
