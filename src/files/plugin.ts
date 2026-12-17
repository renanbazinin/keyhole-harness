import { estimateTokens } from "../core/tokens.js";
import type {
  ContextBlock,
  ExtraToolDefinition,
  Plugin,
  QuestionContext,
  QuestionHooks,
  SourceStore,
  ToolCall,
  ToolDeclaration,
  ToolDefinition,
  ToolResult,
} from "../core/types.js";
import { resolveBudget } from "./budget.js";
import { checkCitations } from "./citations.js";
import { evidenceOf, mergeRanges, stubResult } from "./masking.js";
import { ingestDocument, withTableProfiles } from "./ingest.js";
import { canBeReadWhole, cardTableTokens, planDocuments, renderCard, renderToolGuide } from "./plan.js";
import { BUILTIN_SKILLS } from "./skills/builtin.js";
import { runSkills } from "./skills/run.js";
import { hasTable } from "./tables.js";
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
  Skill,
  SkillRun,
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
  /** true: offer the question's tools a store (`ToolContext.sources`) for text too long for the
   *  window, such as a web page. Each text comes back as a card and is read with the file tools,
   *  which are then offered from the start. The texts are kept in memory for the question only. */
  sources?: boolean;
  /** The skills it runs before the first request (BUILTIN_SKILLS by default); false: none. */
  skills?: false | readonly Skill[];
}): Plugin {
  const skills = options.skills === false ? [] : (options.skills ?? BUILTIN_SKILLS);
  const begin = (
    question: QuestionContext,
    budget: Budget,
    docs: StoredDocument[],
  ): { hooks: QuestionHooks; startSkills(): Promise<void> } => {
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

    // By content: a CSV profile or a pipe table, in a file of any format.
    const hasTables = docs.some((d) => hasTable(d.meta));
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
      hasSearchable: plan.searchable.length > 0 || options.sources === true,
      wholeReads: options.wholeDocumentAnalysis !== false && canWholeRead,
      hasTables,
      maxWholeDocumentReads: options.maxWholeDocumentReads,
      extraTools: options.extraTools,
      onWholeReadUsage: (u) => question.addUsage(u),
    });

    // Texts put in the question's store. Results from web pages carry untrusted: true, as the web
    // tools' own results do.
    const webIds = new Set<string>();
    let nextSource = 1;
    const sources: SourceStore | undefined =
      options.sources === true
        ? {
            async put(source) {
              let id: string;
              do id = `${source.kind}-${nextSource++}`;
              while (Object.hasOwn(namesById, id));
              const doc = await ingestDocument({
                id,
                name: source.name,
                text: source.text,
                format: source.kind === "web" ? "markdown" : "text",
              });
              await toolSet.addSource(doc);
              namesById[id] = source.name;
              if (source.kind === "web") webIds.add(id);
              return { id, card: renderCard(doc.meta, doc.meta.previewLines, "not_offered", cardTableTokens(budget)) };
            },
            async delete(id) {
              await toolSet.removeSource(id);
              webIds.delete(id);
            },
            // `characters` is for the passages: the result's other fields, which echo the name and
            // the query, get room of their own.
            search: (id, query, characters, signal) => {
              const echo = JSON.stringify({
                document: namesById[id] ?? "",
                mode: "keywords",
                query,
                note: "Passage cut to lines 0000000-0000000 to fit size limit.",
              }).length;
              return toolSet.execute(
                TOOL_NAMES.search,
                { document_id: id, query, mode: "keywords", max_results: 1 },
                { maxResultCharacters: characters + echo },
                signal,
              );
            },
          }
        : undefined;
    const fromWeb = (args: Record<string, unknown>) =>
      typeof args.document_id === "string" && webIds.has(args.document_id.trim());

    // Every tool runs and is described through the tool set by name, so an extra tool still wins
    // a name clash. File tools that are not declared still run when the model calls them.
    const definition = (declaration: ToolDeclaration, hidden: boolean): ToolDefinition => ({
      declaration,
      ...(hidden ? { hidden: true } : {}),
      execute: sources
        ? async (args, ctx) => {
            if (!fromWeb(args)) return toolSet.execute(declaration.name, args, {}, ctx.signal);
            // Room for the mark within the usual size of a result; first, so that a cut keeps it.
            const room = budget.toolResultCharacters - 20;
            const result = await toolSet.execute(declaration.name, args, { maxResultCharacters: room }, ctx.signal);
            return typeof result.error === "string" ? result : { untrusted: true, ...result };
          }
        : (args, ctx) => toolSet.execute(declaration.name, args, {}, ctx.signal),
      describe: (args) => toolSet.describe(declaration.name, args),
      ...FILE_RULES,
      // A stand-in or a shrunk result can keep some of a web page's text: it keeps the mark too.
      ...(sources
        ? {
            standIn: (call: ToolCall, result: ToolResult) => {
              const stub = stubResult(call, result);
              return stub && result.untrusted === true ? { untrusted: true, ...stub } : stub;
            },
            shrink: (result: ToolResult, characters: number) => {
              if (result.untrusted !== true) return fitAnswer(result, characters);
              const shrunk = fitAnswer(result, characters - 20);
              return shrunk.untrusted === true ? shrunk : { untrusted: true, ...shrunk };
            },
          }
        : {}),
    });
    const tools = toolSet.declarations.map((declaration) => definition(declaration, false));
    const declared = new Set(toolSet.declarations.map((declaration) => declaration.name));
    for (const declaration of Object.values(BUILTIN_DECLARATIONS)) {
      if (!declared.has(declaration.name)) tools.push(definition(declaration, true));
    }

    // The skills, asked before the first request: for a question with a file that is a table, when the
    // loop has a turn for the call and aggregate_table is the file tool's own. One that ran gives the
    // loop its call as turn 1, and its body for the system text.
    let skillRuns: SkillRun[] = [];
    let skillCall: ToolCall | undefined;
    let skillBody: string | undefined;
    const startSkills = async (): Promise<void> => {
      const last = question.messages?.at(-1);
      if (skills.length === 0 || !question.userText.trim() || (last && last.role !== "user")) return;
      if ((question.maxTurns ?? 2) < 2 || !declared.has(TOOL_NAMES.aggregate)) return;
      if (options.extraTools?.some((extra) => extra.declaration.name === TOOL_NAMES.aggregate)) return;
      try {
        const outcome = await runSkills(question, docs, skills);
        skillRuns = outcome.runs;
        skillCall = outcome.call;
        skillBody = outcome.body;
      } catch {
        // A skill that failed is left out, and the question runs without it. An abort is thrown.
        question.signal?.throwIfAborted();
      }
    };

    const inlineBlocksText = plan.inline.map((m) => plan.cards[m.id] ?? "").filter(Boolean).join("\n\n");
    const cardBlocksText = plan.searchable.map((m) => plan.cards[m.id] ?? "").filter(Boolean).join("\n\n");
    const inlineDocsTokensBase = estimateTokens(inlineBlocksText);
    const docCardsTokensBase = estimateTokens(cardBlocksText);

    const hooks: QuestionHooks = {
      tools,
      ...(sources ? { sources } : {}),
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
          ...(skillBody ? [{ placement: "system" as const, text: skillBody }] : []),
          { placement: "first-user", text: inlineBlocksText },
          { placement: "first-user", text: cardBlocksText },
        ];
      },
      firstCalls: () => (skillCall ? [skillCall] : []),
      afterToolCall(call, result) {
        // A tool that brings a passage of a stored text with it (web_fetch's `found`) showed those lines.
        const shown =
          typeof result.document_id === "string" && Array.isArray(result.found)
            ? evidenceOf({ ...call, name: TOOL_NAMES.search, args: { document_id: result.document_id } }, { passages: result.found })
            : undefined;
        const ev = evidenceOf(call, result) ?? (shown ? { ...shown, tool: call.name } : undefined);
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
          // The loop's output numbers, after the legacy keys.
          ...(s.toolListTokens !== undefined ? { toolListTokens: s.toolListTokens } : {}),
          ...(s.outputTokens !== undefined ? { outputTokens: s.outputTokens } : {}),
          ...(s.thinkingBudgetTokens !== undefined ? { thinkingBudgetTokens: s.thinkingBudgetTokens } : {}),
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
          ...(skillRuns.length > 0 ? { skills: skillRuns } : {}),
        };
      },
    };
    return { hooks, startSkills };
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
      if (ids.size === 0) return begin(question, budget, []).hooks;
      return (async () => {
        const docs: StoredDocument[] = [];
        for (const id of ids) {
          const doc = await options.store.get(id);
          if (!doc) continue;
          const current = withTableProfiles(doc);
          // A file an older version stored is profiled again, and stored so, while the store still
          // has it: its details then match what the question sends. A failed write changes nothing.
          if (current !== doc) {
            try {
              if (await options.store.getMeta(id)) await options.store.put(current);
            } catch {
              // The file is used as profiled; the store keeps the older details.
            }
          }
          docs.push(current);
        }
        const started = begin(question, budget, docs);
        await started.startSkills();
        return started.hooks;
      })();
    },
  };
}
