import { estimateTokens } from "../core/tokens.js";
import type {
  ContextBlock,
  ExtraToolDefinition,
  Plugin,
  QuestionContext,
  QuestionHooks,
  ToolCall,
  ToolDeclaration,
  ToolDefinition,
} from "../core/types.js";
import { resolveBudget } from "./budget.js";
import { checkCitations } from "./citations.js";
import { evidenceOf, mergeRanges, stubResult } from "./masking.js";
import { canBeReadWhole, planDocuments, renderToolGuide, TABLE_FORMATS } from "./plan.js";
import {
  alreadyShown,
  BUILTIN_DECLARATIONS,
  createDocumentTools,
  failureKind,
  fitAnswer,
  repeatedFailureHint,
  TOOL_NAMES,
  toolResultSummary,
} from "./tools.js";
import type {
  AskResult,
  Budget,
  CitationReport,
  CoverageMap,
  DocumentStore,
  Evidence,
  HarnessEvent,
  StoredDocument,
  TurnBudgetSnapshot,
} from "./types.js";

/** The rules of the file tools, which every tool of the plugin follows (extra tools too, as before). */
const FILE_RULES = {
  summarize: toolResultSummary,
  alreadyShown,
  repeatedFailure(call: ToolCall): { kind: string; hint: string } | undefined {
    const kind = failureKind(call);
    return kind ? { kind, hint: repeatedFailureHint(call) } : undefined;
  },
  standIn: stubResult,
  shrink: fitAnswer,
};

/**
 * The file tools as a plugin of the core loop: for each question it loads the attached files, plans
 * which go into the request whole and which become cards, offers the file tools (and the extra
 * tools), keeps evidence and coverage, and checks the answer's line citations.
 * Put it first in `plugins`: its `snapshot` and `result` hooks rebuild the objects in the legacy key
 * order, so fields that a plugin before it added are lost.
 */
export function files(options: {
  store: DocumentStore;
  documentIds: readonly string[];
  /** A resolved budget (what `resolveBudget` returns), used as it is. */
  budget?: Budget;
  wholeDocumentAnalysis?: boolean;
  maxWholeDocumentReads?: number;
  /** Other tools to offer after the file tools. The guide lists them, and their results follow the
   *  file tools' size rules. */
  extraTools?: ExtraToolDefinition[];
}): Plugin {
  const begin = (question: QuestionContext, budget: Budget, docs: StoredDocument[]): QuestionHooks => {
    const { model } = question;
    const emit = (event: HarnessEvent) => question.emit(event);

    const namesById: Record<string, string> = Object.fromEntries(
      docs.map((d) => [d.meta.id, d.meta.name]),
    );

    const plan = planDocuments(docs, budget);
    emit({ type: "plan", timestamp: Date.now(), plan, bypassHarness: false });

    // Initialize CoverageMap
    const inlineIdSet = new Set(plan.inline.map((m) => m.id));
    const coverage: CoverageMap = {};
    for (const d of docs) {
      const isInline = inlineIdSet.has(d.meta.id);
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
    const rawDocumentsTokens = plan.totalDocumentTokens;
    const evidence: Evidence[] = [];

    const hasTables = docs.some((d) => TABLE_FORMATS.has(d.meta.format));
    const canWholeRead =
      options.wholeDocumentAnalysis !== false &&
      typeof model.generateText === "function" &&
      plan.searchable.some((m) => canBeReadWhole(m, budget));

    const toolSet = createDocumentTools({
      store: options.store,
      documentIds: docs.map((d) => d.meta.id),
      names: namesById,
      budget,
      generate: model.generateText,
      hasSearchable: plan.searchable.length > 0,
      wholeReads: options.wholeDocumentAnalysis !== false && canWholeRead,
      hasTables,
      maxWholeDocumentReads: options.maxWholeDocumentReads,
      extraTools: options.extraTools,
      onWholeReadUsage: (u) => question.addUsage(u),
    });

    // Every tool runs and is described through the tool set by name, so an extra tool still wins
    // a name clash. File tools that are not declared still run when the model calls them.
    const definition = (declaration: ToolDeclaration, hidden: boolean): ToolDefinition => ({
      declaration,
      ...(hidden ? { hidden: true } : {}),
      execute: (args, ctx) => toolSet.execute(declaration.name, args, {}, ctx.signal),
      describe: (args) => toolSet.describe(declaration.name, args),
      ...FILE_RULES,
    });
    const tools = toolSet.declarations.map((declaration) => definition(declaration, false));
    const declared = new Set(toolSet.declarations.map((declaration) => declaration.name));
    for (const declaration of Object.values(BUILTIN_DECLARATIONS)) {
      if (!declared.has(declaration.name)) tools.push(definition(declaration, true));
    }

    const inlineBlocksText = plan.inline.map((m) => plan.cards[m.id] ?? "").filter(Boolean).join("\n\n");
    const cardBlocksText = plan.searchable.map((m) => plan.cards[m.id] ?? "").filter(Boolean).join("\n\n");
    const inlineDocsTokensBase = estimateTokens(inlineBlocksText);
    const docCardsTokensBase = estimateTokens(cardBlocksText);

    return {
      tools,
      context(): ContextBlock[] {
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
        const guide = renderToolGuide(plan.searchable, {
          hasTables,
          hasWholeRead: canWholeRead,
          extraTools: options.extraTools,
        });
        return [
          { placement: "system", text: guide },
          { placement: "first-user", text: inlineBlocksText },
          { placement: "first-user", text: cardBlocksText },
        ];
      },
      afterToolCall(call, result) {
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
      },
      afterToolRound() {
        emit({ type: "coverage_update", timestamp: Date.now(), coverage: { ...coverage } });
      },
      snapshot(s): TurnBudgetSnapshot {
        const inlineDocsTokens = Math.ceil(inlineDocsTokensBase * s.tokenScale);
        const docCardsTokens = Math.ceil(docCardsTokensBase * s.tokenScale);
        const rawBaseline = rawDocumentsTokens + s.systemTokens + s.historyTokens;
        return {
          turn: s.turn,
          contextTokens: s.contextTokens,
          systemTokens: s.systemTokens,
          inlineDocsTokens,
          docCardsTokens,
          historyTokens: s.historyTokens,
          activeToolsTokens: s.activeToolsTokens,
          standInsTokens: s.standInsTokens,
          totalSentTokens: s.totalSentTokens,
          freeTokens: s.freeTokens,
          rawDocumentsTokens,
          savingsPercent:
            rawBaseline > 0
              ? Math.max(0, Math.round((1 - s.totalSentTokens / rawBaseline) * 1000) / 10)
              : 0,
          tokenScale: s.tokenScale,
        };
      },
      result(result, failed): AskResult {
        const citations: CitationReport = checkCitations(result.text, evidence, namesById);
        if (!failed) {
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
        }

        // The loop's snapshots and events are the ones this plugin and the loop made: read them back
        // as the legacy types.
        const budgetSnapshots = result.budgetSnapshots as TurnBudgetSnapshot[];
        const lastSnap = budgetSnapshots.at(-1);
        return {
          text: result.text,
          ...(result.thinking ? { thinking: result.thinking } : {}),
          answered: result.answered,
          bypassed: false,
          plan,
          budget,
          turns: result.turns,
          finishReason: result.finishReason,
          usage: result.usage,
          evidence,
          citations,
          coverage,
          toolTurns: result.toolTurns,
          steps: result.steps,
          budgetSnapshots,
          events: result.events as HarnessEvent[],
          rawDocumentsTokens,
          finalSentTokens: result.finalSentTokens,
          savingsPercent: lastSnap?.savingsPercent ?? 0,
          tokenScale: result.tokenScale,
        };
      },
    };
  };

  return {
    name: "files",
    start(question) {
      const budget =
        options.budget ??
        resolveBudget(
          { contextTokens: question.contextTokens },
          { maxRequestBytes: question.model.capabilities.maxRequestBytes },
        );
      const ids = new Set(options.documentIds);
      // With no file to load nothing is awaited, so the question runs up to the first request at once.
      if (ids.size === 0) return begin(question, budget, []);
      return (async () => {
        const docs: StoredDocument[] = [];
        for (const id of ids) {
          const doc = await options.store.get(id);
          if (doc) docs.push(doc);
        }
        return begin(question, budget, docs);
      })();
    },
  };
}
