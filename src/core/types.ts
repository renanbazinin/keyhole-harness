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
  /** The most the loop asks for: set it to the model's output limit. */
  outputTokens?: number;
  appendOnly?: boolean;
  clearsToolResults?: boolean;
  /** The adapter switches the model's thinking off when a request says `thinking: "off"`. Only then
   *  does the loop hold thinking to a budget, and take the answer step after a stop (the same request
   *  again, with thinking off): with any other adapter the model would only think again. */
  switchesThinkingOff?: boolean;
  /** The text the adapter adds to a request for its tools: the list, and any line about them; ""
   *  when it adds none. The loop counts it in the request. Without it, the loop counts the
   *  declarations as JSON. */
  toolListText?: (tools: readonly ToolDeclaration[], toolChoice: "auto" | "none") => string;
  /** The text the adapter sends for a tool call, and for a call's result: what a tool round takes in
   *  the request. The loop counts it, with the chat format's markers for the round's two messages (its
   *  calls, then their results, each item on its own line). Without them, the loop counts a call as
   *  its name and arguments and a result as its JSON, with 8 tokens apiece for the markers. */
  toolCallText?: (call: ToolCall) => string;
  toolResultText?: (call: ToolCall, result: ToolResult) => string;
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
   *  (WebLLM: `enable_thinking: false`) and says so in `capabilities.switchesThinkingOff`; an adapter
   *  that cannot ignores it. */
  thinking?: "off";
  /** "form": a short request a plugin sends before the loop's first one (askForm), whose reply is a
   *  few "field: answer" lines. Absent on the loop's own requests. */
  purpose?: "form";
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
  /** The request's own signal: the loop aborts it with the question's, and also to stop a reply.
   *  On an abort the adapter should stop generating and settle. */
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
  /** Most tool calls run from one reply. Default 8. The plugins' first calls (QuestionHooks.firstCalls)
   *  all run. */
  callsPerTurn?: number;
  /** How many of the latest tool rounds keep their full results. Default 2. */
  keepFullRounds?: number;
  /** Thinking's share of the output room, from 0 to 1. Default 0.5. The loop holds thinking to it,
   *  and the answer keeps its room, only with an adapter that switches thinking off
   *  (`capabilities.switchesThinkingOff`); with any other adapter only thinking that loops is stopped. */
  thinkingShare?: number;
  /** The token scale to start from: what the estimates are multiplied by. Give the last question's
   *  `HarnessResult.tokenScale` with the same model, and the loop keeps what the replies' counts of
   *  their requests taught it. Default `model.capabilities.tokenScale`, else 1. */
  tokenScale?: number;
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
  /** The text messages sent: the chat, the notes the loop adds, and the opening of the reply that the
   *  chat format adds. Not the plugins' first-user blocks, which totalSentTokens holds too. */
  historyTokens: number;
  activeToolsTokens: number;
  standInsTokens: number;
  /** Everything sent, the plugins' first-user blocks included. */
  totalSentTokens: number;
  freeTokens: number;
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

export type HarnessResult = {
  text: string;
  thinking?: string;
  answered: boolean;
  turns: number;
  /** The last reply's finish reason: the model's own, or the loop's: "loop" (the answer started
   *  repeating itself and was cut) or "thinking_stopped" (the last request's thinking was stopped,
   *  and no text followed). */
  finishReason?: string;
  usage: ModelUsage & { requests: number };
  toolTurns: ToolTurn[];
  steps: ToolStepRecord[];
  budgetSnapshots: BudgetSnapshot[];
  events: Array<LoopEvent | PluginEvent>;
  finalSentTokens: number;
  /** The token scale after the question: give it as the next question's `tokenScale` (in
   *  `HarnessConfig`) with the same model. */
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
  | {
      type: "thinking_stopped";
      timestamp: number;
      turn: number;
      /** "budget": thinking used its share of the output room. "loop": it started repeating itself. */
      reason: "budget" | "loop";
      thinkingTokens: number;
      /** The request's thinking budget as the loop worked it out (0: it asked for no thinking). The
       *  loop holds thinking to it only with an adapter that switches thinking off. */
      budgetTokens: number;
      /** The answer step follows: the same request again, with thinking switched off. Only a request
       *  that asked for thinking takes one, and only with an adapter that switches thinking off
       *  (`capabilities.switchesThinkingOff`). */
      answerStep: boolean;
    }
  | {
      type: "answer_stopped";
      timestamp: number;
      turn: number;
      /** The reply started repeating itself; it was stopped and the repeated part cut. */
      reason: "loop";
      keptCharacters: number;
    }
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
  /** The question's messages: the earlier turns of the chat too. A frozen copy, to read only. */
  messages?: readonly ChatMessage[];
  /** The most turns the loop takes for this question. */
  maxTurns?: number;
  /** What the loop's estimates start out multiplied by (HarnessConfig.tokenScale, else the adapter's). */
  tokenScale?: number;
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
   *  no tools or only one turn. The first calls of every plugin run together in turn 1, in plugin
   *  order, however many there are: callsPerTurn does not hold them. */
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
