// The core's public types: the model, messages, tools, steps and usage, and the contract between
// the loop and its plugins (zero node: imports).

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
  /** "off": answer without thinking. An adapter that can switch thinking off for this model does
   *  (WebLLM: `enable_thinking: false`); an adapter that cannot ignores it. */
  thinking?: "off";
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

// --- The harness ---

export type HarnessConfig = {
  model: ModelAdapter;
  plugins?: Plugin[];
  /** The system text. The language rule and the plugins' system blocks follow it. */
  system: string;
  /** The notes the loop itself sends to the model. */
  notes: LoopNotes;
  /** The model's window in tokens. Default 8,192; the model's own limit can only lower it. */
  contextTokens?: number;
  /** Most model turns for one question. Default 8. */
  maxTurns?: number;
  /** Most tool calls run from one reply. Default 8. */
  callsPerTurn?: number;
  /** How many of the latest tool rounds keep their full results. Default 2. */
  keepFullRounds?: number;
};

export type LoopNotes = {
  /** Sent as a user message before the last turn when the last message is a tool round. */
  finalAnswer: string;
  /** Sent once when a reply in a tool turn is empty. */
  emptyReply: string;
  /** Sent once when every tool call of a reply is malformed. */
  malformedCall: string;
  /** Sent once when the final reply has no text. */
  noAnswerText: string;
};

export type Harness = { ask(question: Question): Promise<HarnessResult> };

export type Question = {
  messages: readonly ChatMessage[];
  signal?: AbortSignal;
  onText?(delta: string): void;
  onThinking?(delta: string): void;
  /** Loop events and the plugins' own events. Narrow a loop event with a cast. */
  onEvent?(event: LoopEvent | PluginEvent): void;
};

export type BudgetSnapshot = {
  turn: number;
  contextTokens: number;
  systemTokens: number;
  historyTokens: number;
  activeToolsTokens: number;
  standInsTokens: number;
  /** Everything sent, the plugins' first-user blocks included. */
  totalSentTokens: number;
  freeTokens: number;
  tokenScale: number;
  reportedInputTokens?: number;
};

export type HarnessResult = {
  text: string;
  thinking?: string;
  answered: boolean;
  turns: number;
  finishReason?: string;
  usage: ModelUsage & { requests: number };
  toolTurns: ToolTurn[];
  steps: ToolStepRecord[];
  budgetSnapshots: BudgetSnapshot[];
  events: Array<LoopEvent | PluginEvent>;
  finalSentTokens: number;
  tokenScale: number;
};

/** The events the loop emits itself. */
export type LoopEvent =
  | { type: "turn_start"; timestamp: number; turn: number; maxTurns: number; phase: "tools" | "final" }
  | { type: "token_budget"; timestamp: number; snapshot: BudgetSnapshot }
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
      strategy: "mask_rounds" | "shrink_results";
      details: string;
      newKeepFullRounds?: number;
    }
  | { type: "thinking_delta"; timestamp: number; turn: number; delta: string }
  | { type: "text_delta"; timestamp: number; turn: number; delta: string }
  | { type: "complete"; timestamp: number; result: HarnessResult }
  | {
      type: "error";
      timestamp: number;
      message: string;
      kind?: ModelErrorKind;
      partial?: HarnessResult;
    };

/** An event of a plugin's own. */
export type PluginEvent = { type: string; timestamp: number; [key: string]: unknown };

// --- Plugins ---

export type Plugin = {
  /** A name for people: logs and error texts. The loop does not read it yet. */
  name: string;
  /** Called once for each question, before the messages are checked and before anything is sent.
   *  What it returns holds for that question only. Return the hooks directly when nothing has to be
   *  awaited: the loop awaits only a promise. */
  start(question: QuestionContext): QuestionHooks | Promise<QuestionHooks>;
};

export type QuestionContext = {
  model: ModelAdapter;
  contextTokens: number;
  /** The text of the latest user message. */
  userText: string;
  signal?: AbortSignal;
  /** Sends an event of the plugin's own to the caller, in order with the loop's events. */
  emit(event: PluginEvent): void;
  /** Adds the usage of a model call that a tool made itself. Each call of addUsage counts as one request. */
  addUsage(usage: Partial<ModelUsage>): void;
};

export type QuestionHooks = {
  /** Tools for this question. */
  tools?: ToolDefinition[];
  /** Text for the request. Called once, after the messages were checked and before the first turn. */
  context?(): ContextBlock[];
  /** Tool calls the loop makes in the model's place, as turn 1, before the model's first request: for
   *  a step a small model is known to skip. Called once, after `context`; not used when the loop has
   *  no tools or only one turn. */
  firstCalls?(): ToolCall[];
  /** Called for every tool call that got an answer (run, answered from an earlier call, or refused as
   *  malformed), before its tool_call_end event. Every plugin sees every call. Not called for calls
   *  over the per-turn limit. */
  afterToolCall?(call: ToolCall, result: ToolResult): void;
  /** Called after each round of tool calls, once its answers are in the messages. */
  afterToolRound?(): void;
  /** Returns the snapshot with the plugin's numbers added. The loop emits and keeps the object it gets back. */
  snapshot?(snapshot: BudgetSnapshot): BudgetSnapshot;
  /** Called once when the question ends: with the result after an answer, or with the partial result
   *  after an error (`failed`). Returns the result with the plugin's fields added; the loop emits and
   *  returns that object. After an error it must not emit. */
  result?(result: HarnessResult, failed: boolean): HarnessResult;
  /** A store for text that is too large for the window. Tools get the first one that a plugin offers. */
  sources?: SourceStore;
};

export type ToolDefinition = {
  declaration: ToolDeclaration;
  execute(args: Record<string, unknown>, ctx: ToolContext): Promise<ToolResult>;
  /** One line for the UI. Default: the tool's name. */
  describe?(args: Record<string, unknown>): string;
  /** true: the declaration is not sent, but the tool runs when the model calls it. */
  hidden?: boolean;
  /** One short line about a result, for the UI. Default: "failed: …" for an error, else "ok". */
  summarize?(result: ToolResult): string;
  /** If an earlier call of this question already showed what `call` asks for: the short answer to
   *  give instead of running the tool again. */
  alreadyShown?(call: ToolCall, earlier: { call: ToolCall; result: ToolResult }): ToolResult | undefined;
  /** For a failed call: the kind of failure, and the hint to add when the same kind fails twice in a row. */
  repeatedFailure?(call: ToolCall): { kind: string; hint: string } | undefined;
  /** The stand-in for an old result (it must have `dropped: true`), or undefined to leave the result
   *  as it is. A fixed rule, never a model call. */
  standIn?(call: ToolCall, result: ToolResult): ToolResult | undefined;
  /** A shorter form of a result, at most `characters` long, for a request that does not fit. */
  shrink?(result: ToolResult, characters: number): ToolResult;
};

export type ToolContext = { signal?: AbortSignal; sources?: SourceStore };

export type ContextBlock = {
  /** "system": a section of the system text, after the language rule.
   *  "first-user": in front of the first user message; all such blocks become one part, joined by
   *  blank lines. */
  placement: "system" | "first-user";
  text: string;
};

/** Where text that is too large for the window goes. The files plugin implements it. */
export interface SourceStore {
  put(source: {
    kind: "file" | "web" | "conversation" | "tool-result" | "note";
    name: string;
    text: string;
  }): Promise<{ id: string; card: string }>;
  delete(id: string): Promise<void>;
  /** The passages of a stored text that best match `query`, as the store's search tool returns
   *  them, with at most `characters` of passages. */
  search?(id: string, query: string, characters: number, signal?: AbortSignal): Promise<ToolResult>;
}
