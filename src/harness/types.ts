// Shared public contracts for the browser-native TinyHarness (zero node: imports).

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
  distinctEstimate: number;
  min?: string | number;
  max?: string | number;
  samples: string[];
};

export type CsvProfile = {
  separator: string;
  rowCount: number;
  columnCount: number;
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

export type JsonSchema = {
  type: "string" | "integer" | "number" | "boolean" | "object" | "array";
  description?: string;
  enum?: string[];
  properties?: Record<string, JsonSchema>;
  required?: string[];
  items?: JsonSchema;
};

export type ToolDeclaration = {
  name: string;
  description: string;
  parameters: JsonSchema & { type: "object" };
};

export type ToolResult = Record<string, unknown>;

export type ToolCall = {
  id?: string;
  name: string;
  args: Record<string, unknown>;
  problem?: string;
  repaired?: boolean;
  source?: "native" | "xml_tag" | "fenced_json" | "raw_json";
};

export type ToolTurn = {
  role: "tools";
  calls: Array<
    ToolCall & {
      result: ToolResult;
      masked?: boolean;
      deduped?: boolean;
    }
  >;
};

export type BuiltInToolName =
  | "search_document"
  | "read_document"
  | "get_document_overview"
  | "aggregate_table"
  | "analyze_whole_document";

export type ToolName = BuiltInToolName | (string & {});

export type ExtraToolDefinition = {
  declaration: ToolDeclaration;
  execute: (args: Record<string, unknown>, context: { signal?: AbortSignal }) => Promise<ToolResult>;
  describe?: (args: Record<string, unknown>) => string;
};

export type ModelCapabilities = {
  contextTokens?: number;
  maxRequestBytes?: number;
  supportsTools?: boolean;
  supportsStreaming?: boolean;
  tokenScale?: number;
  outputTokens?: number;
  appendOnly?: boolean;
  clearsToolResults?: boolean;
};

export type ModelPart = { text: string };

export type ModelTextMessage = {
  role: "user" | "assistant";
  parts: ModelPart[];
};

export type ToolAnswer = {
  call: ToolCall;
  result: ToolResult;
};

export type ModelToolRound = {
  role: "tools";
  calls: ToolCall[];
  answers: ToolAnswer[];
  raw?: unknown;
};

export type ModelMessage = ModelTextMessage | ModelToolRound;

export type ChatTurn = {
  role: "user" | "assistant" | "model";
  text: string;
};

export type ChatMessage = ChatTurn | ToolTurn | ModelTextMessage;

export type ModelRequest = {
  system: string;
  messages: ModelMessage[];
  tools?: ToolDeclaration[];
  toolChoice?: "auto" | "none";
  maxOutputTokens?: number;
  temperature?: number;
};

export type ModelUsage = {
  inputTokens: number;
  cachedInputTokens: number;
  outputTokens: number;
  thoughtTokens: number;
};

export type ModelReply = {
  text: string;
  thinking?: string;
  calls: ToolCall[];
  raw?: unknown;
  finishReason?: string;
  finish?: "complete" | "cut" | "filtered" | "malformed_call" | "empty" | "other";
  usage?: Partial<ModelUsage>;
  providerUsage?: Record<string, unknown>;
};

export type SendHooks = {
  onText?: (delta: string) => void;
  onThinking?: (delta: string) => void;
  /**
   * Called before an adapter re-reports text it already streamed through `onText` as something
   * else (e.g. reasoning, when a server template opened `<think>` in the prompt): `text` is ALL text
   * streamed through `onText` since the request started (or since the previous retraction).
   * Consumers remove it from the visible answer. Optional: adapters that never retract ignore it.
   */
  onTextRetract?: (text: string) => void;
  signal?: AbortSignal;
};

/**
 * What `GenerateText` hands to `onUsage`: token counts plus, when the provider reports one, a copy
 * of its raw usage object (e.g. WebLLM's `usage.extra` speeds).
 */
export type GenerateTextUsage = Partial<ModelUsage> & { providerUsage?: Record<string, unknown> };

export type GenerateText = (request: {
  system: string;
  prompt: string;
  maxOutputTokens: number;
  signal?: AbortSignal;
  onTruncated?: () => void;
  onUsage?: (usage: GenerateTextUsage) => void;
}) => Promise<string>;

export interface ModelAdapter {
  readonly id: string;
  readonly name?: string;
  readonly capabilities: ModelCapabilities;
  send(request: ModelRequest, hooks?: SendHooks): Promise<ModelReply>;
  generateText?: GenerateText;
}

export type ModelErrorKind =
  | "context_overflow"
  | "quota"
  | "rate_limit"
  | "timeout"
  | "unreachable"
  | "server"
  | "auth"
  | "invalid";

export type ModelErrorClass = {
  kind: ModelErrorKind;
  limitTokens?: number;
  requestedTokens?: number;
};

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
  historyTokens: number;
  activeToolsTokens: number;
  standInsTokens: number;
  totalSentTokens: number;
  freeTokens: number;
  rawDocumentsTokens: number;
  savingsPercent: number;
  tokenScale: number;
  reportedInputTokens?: number;
};

export type ToolStepRecord = {
  id: string;
  turn: number;
  name: string;
  args: Record<string, unknown>;
  describe: string;
  summary: string;
  startedAt: number;
  durationMs: number;
  resultChars: number;
  resultTokens: number;
  deduped?: boolean;
  sameAsToolTurn?: number;
  masked?: boolean;
  repaired?: boolean;
  error?: string;
  result?: ToolResult;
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
  | { type: "citations_verified"; timestamp: number; report: CitationReport }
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
  wholeDocumentAnalysis?: boolean;
  extraTools?: ExtraToolDefinition[];
  /** Bypass harness cards/tools and send raw truncated document text for side-by-side comparison. */
  bypassHarness?: boolean;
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
};
