// The types of the files side and of askWithHarness (zero node: imports).
import type {
  ChatMessage,
  ExtraToolDefinition,
  LoopEvent,
  ModelAdapter,
  ModelErrorKind,
  ModelUsage,
  Plugin,
  ToolCall,
  ToolStepRecord,
  ToolTurn,
} from "../core/types.js";

export type DocumentFormat =
  | "log"
  | "csv"
  | "json"
  | "jsonl"
  | "markdown"
  | "code"
  | "text";

export type OutlineEntry = {
  /** 1-based line number in the normalized text. */
  line: number;
  /** 1 is top level. */
  level: number;
  title: string;
  kind?: "heading" | "function" | "class" | "interface" | "type" | "export" | "section";
};

export type LogIssue = {
  template: string;
  level: string;
  count: number;
  firstLine: number;
  lastLine?: number;
};

export type LogProfile = {
  levels: Record<string, number>;
  firstTimestamp?: string;
  lastTimestamp?: string;
  topIssues: LogIssue[];
};

export type CsvColumnProfile = {
  name: string;
  type: "number" | "date" | "boolean" | "string" | "empty";
  nonEmpty: number;
  /** Distinct non-empty values, told apart as aggregate_table does (valueKey): exact up to 2,000. */
  distinctEstimate: number;
  min?: string | number;
  max?: string | number;
  /** The first 3 distinct cells; one over 40 characters is cut, and ends in "…". */
  samples: string[];
  /** true: more than 2,000 distinct values, and distinctEstimate stops at 2,000. */
  distinctCapped?: boolean;
  /** Every distinct value, written as its first cell, in file order: only when there are at most 50
   *  of them in at most 2,000 characters. */
  values?: string[];
};

export type CsvProfile = {
  separator: string;
  rowCount: number;
  columnCount: number;
  columns: CsvColumnProfile[];
  /** The header's line. A profile stored by an older version has none, and is made again on load. */
  headerLine?: number;
};

/** A pipe table in a file that is not a CSV: a Markdown table, or a spreadsheet laid out as one. */
export type TableProfile = {
  /** Its number, as aggregate_table's `table` counts tables. */
  table: number;
  /** The header's line. */
  line: number;
  /** The line of its last row. */
  lastLine: number;
  /** The rows under the header, as aggregate_table reads them. */
  rows: number;
  columns: CsvColumnProfile[];
};

export type DocumentMeta = {
  id: string;
  name: string;
  mimeType: string;
  format: DocumentFormat;
  /** Byte size of the original input. */
  bytes: number;
  /** UTF-8 byte length of the normalized text. */
  textBytes: number;
  /** Byte length inside a JSON string. */
  jsonBytes: number;
  characters: number;
  lines: number;
  estimatedTokens: number;
  wrappedLines: number;
  lineSplits?: number[];
  outline: OutlineEntry[];
  logProfile?: LogProfile;
  csvProfile?: CsvProfile;
  /** The pipe tables of a file that is not a CSV, each with at least one row: the first 10. */
  tables?: TableProfile[];
  /** How many pipe tables with rows the file has, when it has more than the 10 in `tables`. */
  tableCount?: number;
  /** First lines cached for fast card rendering. */
  previewLines: string[];
  createdAt: string;
};

export type StoredDocument = {
  meta: DocumentMeta;
  text: string;
  /** 0-based UTF-16 start offset of each 1-based line (optional cache). */
  lineStarts?: number[];
};

export interface DocumentStore {
  put(document: StoredDocument): Promise<void>;
  get(id: string): Promise<StoredDocument | undefined>;
  getMeta(id: string): Promise<DocumentMeta | undefined>;
  readLines(id: string, startLine: number, endLine: number): Promise<string[]>;
  list(): Promise<DocumentMeta[]>;
  delete(id: string): Promise<boolean>;
  clear?(): Promise<void>;
}

export type Budget = {
  contextTokens: number;
  maxRequestBytes: number;
  inlineTokens: number;
  reservedTokens: number;
  mapChunkTokens: number;
  maxMapChunks: number;
  toolResultCharacters: number;
};

export type DocumentPlanDecision = {
  documentId: string;
  name: string;
  format: DocumentFormat;
  lines: number;
  estimatedTokens: number;
  placement: "inline" | "card";
  reason: string;
};

export type DocumentPlan = {
  inline: DocumentMeta[];
  searchable: DocumentMeta[];
  inlineTokens: number;
  inlineBytes: number;
  totalDocumentTokens: number;
  inlineThreshold: number;
  /** Rendered prompt block per document ID (full numbered text for inline, compact card for searchable). */
  cards: Record<string, string>;
  decisions: DocumentPlanDecision[];
};

export type BuiltInToolName =
  | "search_document"
  | "read_document"
  | "get_document_overview"
  | "aggregate_table"
  | "analyze_whole_document";

export type ToolName = BuiltInToolName | (string & {});

export type NumberRange = [from: number, to: number];

export type Evidence = {
  tool: string;
  documentId: string;
  document?: string;
  lines?: NumberRange[];
  query?: string;
  mode?: string;
  totalMatchingLines?: number;
  whole?: boolean;
  callId?: string;
};

export type LineCitation = {
  document?: string;
  documentId?: string;
  from: number;
  to: number;
  form: "line" | "row";
  status: "supported" | "unsupported" | "unchecked";
};

export type CitationReport = {
  checked: number;
  supported: number;
  unchecked: number;
  unsupported: Array<{ document: string; line: number }>;
  citations: LineCitation[];
};

export type CoverageFileEntry = {
  documentId: string;
  name: string;
  totalLines: number;
  placement: "inline" | "card";
  matchedLines: NumberRange[];
  readLines: NumberRange[];
  citedLines: NumberRange[];
};

export type CoverageMap = Record<string, CoverageFileEntry>;

export type TurnBudgetSnapshot = {
  turn: number;
  contextTokens: number;
  systemTokens: number;
  inlineDocsTokens: number;
  docCardsTokens: number;
  /** The text messages sent: the chat, the notes the loop adds, and the opening of the reply that the
   *  chat format adds. Not the plugins' first-user blocks, such as the files sent whole and the cards
   *  (inlineDocsTokens, docCardsTokens). */
  historyTokens: number;
  activeToolsTokens: number;
  standInsTokens: number;
  totalSentTokens: number;
  freeTokens: number;
  rawDocumentsTokens: number;
  savingsPercent: number;
  tokenScale: number;
  reportedInputTokens?: number;
  /** The tool list sent with the request, in tokens: as the adapter writes it
   *  (`capabilities.toolListText`), else as JSON. Part of totalSentTokens. */
  toolListTokens?: number;
  /** The most tokens the model may write in this request: the window, minus the request, minus a margin. */
  outputTokens?: number;
  /** Thinking's share of outputTokens, which the loop holds thinking to; 0 when the request asks for
   *  no thinking. Only with an adapter that switches thinking off (`capabilities.switchesThinkingOff`):
   *  with any other it is absent, as no budget applies. */
  thinkingBudgetTokens?: number;
};

export type HarnessEvent =
  | { type: "plan"; timestamp: number; plan: DocumentPlan; bypassHarness: boolean }
  | { type: "turn_start"; timestamp: number; turn: number; maxTurns: number; phase: "tools" | "final" }
  | { type: "token_budget"; timestamp: number; snapshot: TurnBudgetSnapshot }
  | {
      type: "tool_call_start";
      timestamp: number;
      turn: number;
      callId: string;
      name: string;
      args: Record<string, unknown>;
      describe: string;
      repaired?: boolean;
    }
  | { type: "tool_call_end"; timestamp: number; step: ToolStepRecord }
  | {
      type: "masking_applied";
      timestamp: number;
      turn: number;
      roundsMasked: number;
      tokensFreed: number;
      keepFullRounds: number;
    }
  | {
      type: "nudge_retry";
      timestamp: number;
      turn: number;
      reason: "empty" | "malformed_call" | "no_text";
      attempt: number;
    }
  | {
      type: "overflow_recovery";
      timestamp: number;
      turn: number;
      strategy: "mask_rounds" | "shrink_results" | "replan";
      details: string;
      newKeepFullRounds?: number;
    }
  | { type: "coverage_update"; timestamp: number; coverage: CoverageMap }
  | { type: "thinking_delta"; timestamp: number; turn: number; delta: string }
  | { type: "text_delta"; timestamp: number; turn: number; delta: string }
  /** The loop stopped thinking (its budget was spent, or it looped) or an answer that looped. */
  | Extract<LoopEvent, { type: "thinking_stopped" | "answer_stopped" }>
  | { type: "citations_verified"; timestamp: number; report: CitationReport }
  /** A skill was asked for: what its form got, and the call the harness makes as turn 1 when it ran. */
  | ({ type: "skill_run"; timestamp: number } & SkillRun)
  | { type: "complete"; timestamp: number; result: AskResult }
  | {
      type: "error";
      timestamp: number;
      message: string;
      kind?: ModelErrorKind;
      partial?: AskResult;
    };

export type AskLimits = {
  toolTurns?: number;
  callsPerTurn?: number;
  wholeDocumentReads?: number;
  maxRequests?: number;
};

export type AskOptions = {
  store: DocumentStore;
  model: ModelAdapter;
  documentIds: string[];
  messages: ChatMessage[];
  system?: string;
  budget?: Partial<Budget>;
  limits?: AskLimits;
  maxTurns?: number;
  keepFullRounds?: number;
  /** Thinking's share of the output room, from 0 to 1. Default 0.5. The loop holds thinking to it,
   *  and the answer keeps its room, only with an adapter that switches thinking off
   *  (`capabilities.switchesThinkingOff`); with any other adapter only thinking that loops is stopped.
   *  Passed to the loop (`HarnessConfig.thinkingShare`). */
  thinkingShare?: number;
  /** The token scale to start from: give the last question's `AskResult.tokenScale` with the same
   *  model. Passed to the loop (`HarnessConfig.tokenScale`), and used by the bypass path too. */
  tokenScale?: number;
  wholeDocumentAnalysis?: boolean;
  extraTools?: ExtraToolDefinition[];
  /** More plugins, after the files plugin (for example `web()` from `keyhole-harness/web`). When there
   *  is one, the files plugin also offers them its store for long texts (`files({ sources: true })`). */
  plugins?: Plugin[];
  /** Bypass harness cards/tools and send raw truncated document text for side-by-side comparison. */
  bypassHarness?: boolean;
  /** The skills the harness runs itself (BUILTIN_SKILLS by default); false: none. A list replaces the
   *  built-in ones: give `[...BUILTIN_SKILLS, mine]` to add one. */
  skills?: false | readonly Skill[];
  onText?: (delta: string) => void;
  onThinking?: (delta: string) => void;
  onEvent?: (event: HarnessEvent) => void;
  signal?: AbortSignal;
};

export type AskResult = {
  text: string;
  thinking?: string;
  answered: boolean;
  bypassed: boolean;
  plan: DocumentPlan;
  budget: Budget;
  turns: number;
  /** As `HarnessResult.finishReason`: the model's own, or the loop's "loop" or "thinking_stopped". */
  finishReason?: string;
  usage: ModelUsage & { requests: number };
  evidence: Evidence[];
  citations: CitationReport;
  coverage: CoverageMap;
  toolTurns: ToolTurn[];
  steps: ToolStepRecord[];
  budgetSnapshots: TurnBudgetSnapshot[];
  events: HarnessEvent[];
  rawDocumentsTokens: number;
  finalSentTokens: number;
  savingsPercent: number;
  tokenScale: number;
  /** The skills asked for in this question, in order. Absent when none was. */
  skills?: SkillRun[];
};

// --- Skills ---

/** A list a skill's form takes its choices from: the tables' columns, the values of the columns that
 *  list all of theirs, or those columns, to group by. */
export type SkillSource = "table-columns" | "table-values" | "table-groups";

/** A field of a skill's form: a fixed list of words, or a list the harness makes from the files. */
export type SkillField = { name: string; choices: string[] } | { name: string; source: SkillSource };

/** A step of a skill: a form the model fills in, or a tool the harness calls with its answers. */
export type SkillStep = { kind: "ask"; fields: SkillField[] } | { kind: "tool"; tool: "aggregate_table" };

/** A skill, as parseSkill reads it from Markdown with a frontmatter. */
export type Skill = {
  name: string;
  description: string;
  /** The files it is for: "table", a question with a file that is a table. */
  appliesTo: "table";
  steps: SkillStep[];
  /** The Markdown after the frontmatter. It goes into the system text of a question the skill ran for. */
  body: string;
};

/** An answer of a skill's form that the harness refused. */
export type SkillMiss = {
  /** The ask it came from: 1, or 2 for the second. */
  ask: number;
  field: string;
  /** The answer as written; "" when the reply had none. */
  value: string;
  reason: string;
  /** What the second ask offered instead, the closest first. */
  choices?: string[];
};

/** What happened when a skill was asked for. */
export type SkillRun = {
  skill: string;
  /** The answers read, as written: a field's line, or its lines for a list field. After a second
   *  ask, its reply's answers over the first reply's. */
  picks: Record<string, string | string[]>;
  /** The form requests sent: 0 when the form did not fit the window ("too long"). */
  asks: 0 | 1 | 2;
  /** "ran": the harness makes `call` as turn 1. "none": the model answered that no operation fits.
   *  "skipped": the form was given up (see `reason`), and the question runs without the skill. */
  outcome: "ran" | "none" | "skipped";
  misses: SkillMiss[];
  /** The call the harness makes, when it ran. */
  call?: ToolCall;
  /** Why it was skipped: "unreadable", "cut off", "missed twice", "too long" or "error". */
  reason?: string;
  /** The error's message, for reason "error". */
  error?: string;
};
