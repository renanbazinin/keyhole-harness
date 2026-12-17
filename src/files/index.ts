// keyhole-harness/files: the file tools as a plugin of the core loop (files()), the document store,
// ingest and plan, and askWithHarness, the loop with the file tools as the Studio calls it.
export * from "./types.js";
export { files } from "./plugin.js";
export { askWithHarness } from "./ask.js";
export { DEFAULT_BROWSER_BUDGET, resolveBudget, givenBudget, type ModelLimits } from "./budget.js";
export { DocumentTextError } from "./errors.js";
export {
  looksLikeLog,
  looksLikeCode,
  levelOf,
  extractTimestamp,
  timeKey,
  logTemplate,
  buildLogProfile,
  buildOutline,
  buildCsvProfile,
  pickOutline,
} from "./analyze.js";
export {
  ingestDocument,
  detectFormat,
  createBrowserFiles,
  withTableProfiles,
  type IngestInput,
} from "./ingest.js";
export {
  valueKey,
  resolveColumn,
  hasTable,
  isTable,
  buildTableProfiles,
  type ColumnRef,
  type DatePart,
} from "./tables.js";
export { parseSkill } from "./skills/parse.js";
export { BUILTIN_SKILLS, TABLE_NUMBER_SKILL } from "./skills/builtin.js";
export { MemoryDocumentStore, IndexedDbDocumentStore } from "./store.js";
export {
  planDocuments,
  renderCard,
  renderToolGuide,
  renderInline,
  numberedText,
  numberedSize,
  frameMark,
  formatCount,
  formatBytes,
  outlineLines,
  estimateParts,
  canBeReadWhole,
  TABLE_FORMATS,
} from "./plan.js";
export {
  searchDocument,
  searchTerms,
  unsafeRegexReason,
  unicodeWordPattern,
  GroupCounter,
  GROUP_BY_VALUES,
  REGEX_TIME_LIMIT_MS,
  type GroupBy,
  type GroupCount,
  type GroupResult,
  type LineMatch,
  type RankedPassage,
  type SearchDocumentOptions,
  type SearchDocumentResult,
} from "./search.js";
export {
  aggregateTable,
  parseNumber,
  pipeCells,
  csvSeparator,
  AGGREGATE_OPS,
  FILTER_OPS,
  type AggregateOp,
  type FilterOp,
  type AggregateRequest,
  type AggregateGroup,
  type AggregateResult,
} from "./aggregate.js";
export {
  analyzeWholeDocument,
  saysNothingRelevant,
  citedInPart,
  quoteForm,
  quoteOnLine,
  type AnalyzeWholeOptions,
  type FilterMatchingOptions,
  type WholeDocumentResult,
  type WholeItemsResult,
  type WholeItem,
  type WholeReadLines,
} from "./map-reduce.js";
export {
  TOOL_NAMES,
  BUILTIN_DECLARATIONS,
  createDocumentTools,
  resolveReadRange,
  toolCallKey,
  alreadyShown,
  fitAnswer,
  failureKind,
  repeatedFailureHint,
  toolResultSummary,
  type HarnessToolSet,
} from "./tools.js";
export {
  evidenceOf,
  mergeRanges,
  stubResult,
  maskToolRounds,
} from "./masking.js";
export { checkCitations } from "./citations.js";
