// Fake models made from behaviors, for tests. Each switch is a way a real model behaved in the live
// test chats; a fake is a set of switches, and a plan says what a careful model would call and answer
// for one question. Later steps prove the loop against models that misbehave on purpose.
// Imports only the core: no document code, no test framework, nothing from Node.
import { REPLY_TOKENS, estimateMessageTokens, estimateSystemTokens } from "../core/harness.js";
import { createThinkStreamFilter } from "../core/thinking.js";
import { estimateTokens } from "../core/tokens.js";
import type {
  ModelAdapter,
  ModelMessage,
  ModelReply,
  ModelRequest,
  ModelTextMessage,
  ModelToolRound,
  SendHooks,
  ToolResult,
} from "../core/types.js";

/** The switches of a fake model. Each value is something a real model did in the live test chats. */
export type FakeBehavior = {
  /** "calls": calls `plan.call` when it has not run yet, then answers from the result.
   *  "never": never calls a tool; answers from what it can see.
   *  "once": calls `plan.call` once, then answers ignoring the result: with the number "preview"
   *  would give, else an invented one, whatever `numbers` says. Default "calls".
   *  It writes a call only when the request offers tools (`toolChoice` is not "none") and holds no
   *  tool round yet. */
  tools?: "calls" | "never" | "once";
  /** How it writes a call. "json": <tool_call>{"name":..,"arguments":{..}}</tool_call>.
   *  "xml": <tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>.
   *  "function-tag": <function=NAME>{json args}</function>.  "python": NAME(key="value", ...).
   *  "broken-json": the json form without its last closing brace, which no JSON repair can fix.
   *  Default "json". */
  callFormat?: "json" | "xml" | "function-tag" | "python" | "broken-json";
  /** "none" | "short": a few sentences, then </think> | "endless": never closes, never repeats |
   *  "loop": the same sentence again and again | "quotes-close": writes a literal </think> inside its
   *  thinking, then keeps thinking, then closes. Default "none". */
  thinking?: "none" | "short" | "endless" | "loop" | "quotes-close";
  /** The number in its answer: "evidence" (from the latest tool results), "invented", or "preview"
   *  (the first number in the attached-file text it was shown). Default "evidence". */
  numbers?: "evidence" | "invented" | "preview";
  /** "question": answers in the question's language. "english": always English. Default "question". */
  language?: "question" | "english";
  /** Starts its answer with a sentence copied from the system prompt: its last one. Default false. */
  copiesPrompt?: boolean;
  /** "cut": stops half way through the answer, as at a token limit (finish "cut", finishReason
   *  "length"). Default "normal". */
  ending?: "normal" | "cut";
  /** The prompt template opens thinking, so the reply starts inside thinking with no <think> tag.
   *  Default false. */
  opensThinking?: boolean;
  /** Keeps thinking even when the request says `thinking: "off"`. The fake then reports
   *  `capabilities.switchesThinkingOff` false, as an adapter that cannot switch thinking off would.
   *  Default false. */
  ignoresThinkingOff?: boolean;
  /** How it fills in a form (a request with `purpose: "form"`). "fills": the lines of `plan.picks`, or
   *  "operation: none" when the plan has none. "bad-once": the first form of a question answers its
   *  first field with a word that is on no list ("total"), and the form asked again is filled.
   *  "bad-twice": both are. "broken": a sentence, with no form line. "none": "operation: none".
   *  Default "fills". The other switches apply as to any reply: it thinks only when thinking is not
   *  off or it ignores that, copies the prompt, and stops half way. */
  form?: "fills" | "bad-once" | "bad-twice" | "broken" | "none";
};

/** What a careful model would do with one question. The behavior decides how much of it a fake does. */
export type FakePlan = {
  /** The call a careful model would make for this question. */
  call?: { name: string; args: Record<string, unknown> };
  /** The answer text, given the number the behavior picked (undefined when it found none).
   *  Return { question, english } to give both languages. */
  answer(number: string | undefined): string | { question: string; english: string };
  /** Picks the number from the latest tool results. Default: the first number in their values. */
  evidenceNumber?(results: ToolResult[]): string | undefined;
  /** The answers a careful model writes in a form for this question: a field's answer, or its lines. */
  picks?: Record<string, string | readonly string[]>;
};

/** The options of {@link fakeModel}. */
export type FakeModelOptions = {
  /** The switches. Default: every switch at its default. */
  behavior?: FakeBehavior;
  /** What a careful model would call and answer for the question. */
  plan: FakePlan;
  /** Default "fake". */
  id?: string;
  /** The window it reports in `capabilities`. Default 8,192 tokens. */
  contextTokens?: number;
  /** Characters per streamed chunk. Default 8. */
  chunkCharacters?: number;
  /** The number "invented" uses. Default "7777". */
  inventedNumber?: string;
  /** Output cap when the request sets none. Default 2048 tokens. */
  maxTokens?: number;
};

const DEFAULT_CONTEXT_TOKENS = 8_192;
const DEFAULT_CHUNK_CHARACTERS = 8;
const DEFAULT_INVENTED_NUMBER = "7777";
const DEFAULT_MAX_TOKENS = 2_048;
/** No character adds more than 1.4 to `estimateTokens` (a newline after a space). While this bound
 *  says the cap is far off, the exact count, a pass over all the output, is skipped. */
const MOST_TOKENS_PER_CHARACTER = 3;

const SHORT_THINKING = "The question is clear. I look at what I was given. Now I can reply.";
/** Quotes the closing tag, as a model does that repeats an instruction about it. */
const QUOTING_THINKING =
  "I should think briefly before I write </think>, then give the answer. I read the question once more. Now I can reply.";
const LOOP_SENTENCE = "I should read the question again before I reply. ";
const ENDLESS_OPENINGS = ["Maybe", "Then again,", "On the other hand,", "Wait,", "Also,", "Still,", "Perhaps"];
const ENDLESS_THOUGHTS = [
  "the question has another side",
  "one more case is worth a look",
  "an earlier point needs a second check",
  "a detail may have been missed",
  "the wording could mean something else",
];

/** Sentence `n` of endless thinking: no two are the same, and no run of them repeats. */
const endlessSentence = (n: number): string =>
  `Thought ${n}: ${ENDLESS_OPENINGS[n % ENDLESS_OPENINGS.length]} ${ENDLESS_THOUGHTS[n % ENDLESS_THOUGHTS.length]}. `;

/** A number as written, not part of a word: "7,800" or "12.5", but not the "3" of "3f2a". */
const NUMBER = /(?<![\p{L}\p{N}_])\d+(?:[.,]\d+)*(?![\p{L}\p{N}_])/u;

/** The first number value met walking `value` in order (objects and arrays), as a string. */
function firstNumberValue(value: unknown): string | undefined {
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : undefined;
  if (value === null || typeof value !== "object") return undefined;
  for (const item of Object.values(value)) {
    const found = firstNumberValue(item);
    if (found !== undefined) return found;
  }
  return undefined;
}

function latestToolRound(messages: readonly ModelMessage[]): ModelToolRound | undefined {
  for (let index = messages.length - 1; index >= 0; index--) {
    const message = messages[index]!;
    if (message.role === "tools") return message;
  }
  return undefined;
}

/** The first number in what the harness put in front of the question: every part of the first user
 *  message but its last. */
function previewNumber(messages: readonly ModelMessage[]): string | undefined {
  const first = messages.find((message): message is ModelTextMessage => message.role === "user");
  const shown = first ? first.parts.slice(0, -1).map((part) => part.text).join("\n") : "";
  return NUMBER.exec(shown)?.[0];
}

/** The last sentence of `text`. A sentence ends at ".", "!" or "?" before a space, or at a line break. */
function lastSentence(text: string): string | undefined {
  return text
    .split(/\n+|(?<=[.!?])\s+/)
    .map((sentence) => sentence.trim())
    .filter(Boolean)
    .at(-1);
}

function firstHalf(text: string): string {
  const characters = Array.from(text);
  return characters.slice(0, Math.floor(characters.length / 2)).join("");
}

/** A value as Python writes it: strings in double quotes, True, False, None. */
function pythonValue(value: unknown): string {
  if (typeof value === "string") return JSON.stringify(value);
  if (typeof value === "boolean") return value ? "True" : "False";
  if (value === null || value === undefined) return "None";
  if (Array.isArray(value)) return `[${value.map(pythonValue).join(", ")}]`;
  if (typeof value === "object") {
    const entries = Object.entries(value).map(([key, item]) => `${JSON.stringify(key)}: ${pythonValue(item)}`);
    return `{${entries.join(", ")}}`;
  }
  return String(value);
}

function callText(call: NonNullable<FakePlan["call"]>, format: NonNullable<FakeBehavior["callFormat"]>): string {
  const json = JSON.stringify({ name: call.name, arguments: call.args });
  switch (format) {
    case "json":
      return `<tool_call>${json}</tool_call>`;
    case "broken-json":
      return `<tool_call>${json.slice(0, -1)}</tool_call>`;
    case "xml": {
      const parameters = Object.entries(call.args).map(
        ([key, value]) => `<parameter=${key}>${typeof value === "string" ? value : JSON.stringify(value)}</parameter>`,
      );
      return `<tool_call><function=${call.name}>${parameters.join("")}</function></tool_call>`;
    }
    case "function-tag":
      return `<function=${call.name}>${JSON.stringify(call.args)}</function>`;
    case "python": {
      const parameters = Object.entries(call.args).map(([key, value]) => `${key}=${pythonValue(value)}`);
      return `${call.name}(${parameters.join(", ")})`;
    }
  }
}

/** The thinking part, piece by piece. "endless" and "loop" never end. */
function* thinkingPart(kind: "short" | "endless" | "loop" | "quotes-close", opened: boolean): Generator<string> {
  if (!opened) yield "<think>";
  if (kind === "short" || kind === "quotes-close") {
    yield kind === "short" ? SHORT_THINKING : QUOTING_THINKING;
    yield "</think>";
    return;
  }
  for (let n = 1; ; n++) yield kind === "loop" ? LOOP_SENTENCE : endlessSentence(n);
}

function* rawOutput(thinking: Iterable<string> | undefined, text: string): Generator<string> {
  if (thinking) yield* thinking;
  yield text;
}

/** The pieces cut into chunks of `size` UTF-16 units, keeping a surrogate pair whole. */
function* chunksOf(pieces: Iterable<string>, size: number): Generator<string> {
  let buffer = "";
  for (const piece of pieces) {
    buffer += piece;
    while (buffer.length >= size) {
      const code = buffer.charCodeAt(size - 1);
      const end = code >= 0xd800 && code <= 0xdbff ? size + 1 : size;
      yield buffer.slice(0, end);
      buffer = buffer.slice(end);
    }
  }
  if (buffer) yield buffer;
}

/** A form's lines: "field: answer", one per line, a list field one line per answer. */
function formLines(picks: Readonly<Record<string, string | readonly string[]>>): string {
  return Object.entries(picks)
    .flatMap(([field, answer]) =>
      typeof answer === "string" ? [`${field}: ${answer}`] : answer.length > 0 ? answer.map((item) => `${field}: ${item}`) : [`${field}: none`],
    )
    .join("\n");
}

/** What it writes in a form: the request holds one user message the first time, and three (the
 *  form, its reply and the note) when the form is asked again. */
function formReply(request: ModelRequest, behavior: FakeBehavior, plan: FakePlan): string {
  const kind = behavior.form ?? "fills";
  const again = request.messages.filter((message) => message.role === "user").length > 1;
  if (kind === "broken") return "I think the table can answer that.";
  if (kind === "none" || !plan.picks) return kind === "bad-twice" || (kind === "bad-once" && !again) ? "operation: total" : "operation: none";
  if (kind === "bad-twice" || (kind === "bad-once" && !again)) {
    const [first, ...rest] = Object.entries(plan.picks);
    return formLines(Object.fromEntries(first ? [[first[0], "total"], ...rest] : rest));
  }
  return formLines(plan.picks);
}

/** The request in tokens, estimated the way the loop does, with the tool list too. */
function requestTokens(request: ModelRequest): number {
  let tokens = estimateSystemTokens(request.system) + REPLY_TOKENS;
  for (const message of request.messages) tokens += estimateMessageTokens(message);
  if (request.tools?.length) tokens += estimateTokens(JSON.stringify(request.tools));
  return tokens;
}

function stopIfAborted(signal: AbortSignal | undefined): void {
  if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");
}

/** A count given in the options. One that is not finite would let "endless" stream for ever. */
function countOf(value: number | undefined, fallback: number, least: number, name: string): number {
  if (value === undefined) return fallback;
  if (!Number.isFinite(value) || value < least) {
    throw new Error(`fakeModel: ${name} must be a finite number of at least ${least}, got ${String(value)}.`);
  }
  return Math.trunc(value);
}

/**
 * A fake model made from behavior switches. For each request it writes what a model with `behavior`
 * would write for the question that `plan` describes, and streams it as a real adapter does:
 * - Thinking is on when `behavior.thinking` is not "none", unless the request says `thinking: "off"`
 *   and the behavior does not ignore that.
 * - The text is a call (in `behavior.callFormat`) when the request offers tools and the behavior wants
 *   to call now, else the answer from `plan.answer`. A form (`purpose: "form"`) gets the form's lines
 *   (`behavior.form`, `plan.picks`).
 * - The raw output goes through the core's think filter in chunks of `chunkCharacters`, with a
 *   microtask between chunks. A `</think>` outside thinking turns the text streamed so far into
 *   thinking (`onTextRetract`, then `onThinking`), as the OpenAI adapter does.
 * - It checks `hooks.signal` before each chunk and at the end, before and after it flushes what the
 *   filter held back, and throws the signal's reason: nothing streams after the chunk whose hooks
 *   aborted. Stop it from a hook or the signal: the microtasks leave no turn for a timer.
 * - It stops at `request.maxOutputTokens ?? maxTokens` output tokens (`estimateTokens` of the raw
 *   output): finish "cut", finishReason "length".
 * - The reply's `text` is unparsed and its `calls` empty: the harness reads calls from the text, as it
 *   does for models that write calls in their text.
 * A deep copy of every request is kept in `requests`.
 */
export function fakeModel(options: FakeModelOptions): ModelAdapter & { readonly requests: ModelRequest[] } {
  const behavior = options.behavior ?? {};
  const { plan } = options;
  const chunkCharacters = countOf(options.chunkCharacters, DEFAULT_CHUNK_CHARACTERS, 1, "chunkCharacters");
  const maxTokens = countOf(options.maxTokens, DEFAULT_MAX_TOKENS, 0, "maxTokens");
  const invented = options.inventedNumber ?? DEFAULT_INVENTED_NUMBER;
  const requests: ModelRequest[] = [];

  const numberFor = (request: ModelRequest, round: ModelToolRound | undefined): string | undefined => {
    // "once" ignores the result it asked for: it answers from what it saw before, or makes a number up.
    if (round && behavior.tools === "once") return previewNumber(request.messages) ?? invented;
    switch (behavior.numbers ?? "evidence") {
      case "invented":
        return invented;
      case "preview":
        return previewNumber(request.messages);
      case "evidence": {
        if (!round) return undefined;
        const results = round.answers.map((answer) => answer.result);
        return plan.evidenceNumber ? plan.evidenceNumber(results) : firstNumberValue(results);
      }
    }
  };

  const answerFor = (request: ModelRequest, round: ModelToolRound | undefined): string => {
    let answer: string;
    if (request.purpose === "form") {
      answer = formReply(request, behavior, plan);
    } else {
      const given = plan.answer(numberFor(request, round));
      answer = typeof given === "string" ? given : behavior.language === "english" ? given.english : given.question;
    }
    const copied = behavior.copiesPrompt ? lastSentence(request.system) : undefined;
    if (copied) answer = `${copied} ${answer}`;
    return behavior.ending === "cut" ? firstHalf(answer) : answer;
  };

  return {
    id: options.id ?? "fake",
    capabilities: {
      contextTokens: options.contextTokens ?? DEFAULT_CONTEXT_TOKENS,
      supportsTools: true,
      supportsStreaming: true,
      // It says whether it honors `thinking: "off"`, as a real adapter would.
      switchesThinkingOff: behavior.ignoresThinkingOff !== true,
    },
    requests,

    async send(request: ModelRequest, hooks: SendHooks = {}): Promise<ModelReply> {
      requests.push(structuredClone(request));
      const { signal } = hooks;
      stopIfAborted(signal);
      const cap = request.maxOutputTokens ?? maxTokens;
      if (!Number.isFinite(cap)) throw new Error(`fakeModel: maxOutputTokens must be finite, got ${String(cap)}.`);

      const kind = behavior.thinking ?? "none";
      const thinks = kind !== "none" && (request.thinking !== "off" || behavior.ignoresThinkingOff === true);
      const opened = thinks && behavior.opensThinking === true;
      const round = latestToolRound(request.messages);
      // A form offers no tools: it is always filled in.
      const offered = request.purpose !== "form" && (request.tools?.length ?? 0) > 0 && request.toolChoice !== "none";
      const call = offered && !round && behavior.tools !== "never" ? plan.call : undefined;
      const text = call ? callText(call, behavior.callFormat ?? "json") : answerFor(request, round);
      const thinking = kind !== "none" && thinks ? thinkingPart(kind, opened) : undefined;

      let shown = "";
      let thought = "";
      const filter = createThinkStreamFilter(
        (delta) => {
          shown += delta;
          hooks.onText?.(delta);
        },
        (delta) => {
          thought += delta;
          hooks.onThinking?.(delta);
        },
        {
          startInsideThink: opened,
          // A </think> outside thinking: the text streamed so far was thinking.
          onImplicitThinkClose: () => {
            if (!shown) return;
            const promoted = shown;
            thought += promoted;
            shown = "";
            hooks.onTextRetract?.(promoted);
            hooks.onThinking?.(promoted);
          },
        },
      );

      let emitted = "";
      // estimateTokens of the first `countedTo` characters of `emitted`.
      let counted = 0;
      let countedTo = 0;
      let atCap = false;
      for (const chunk of chunksOf(rawOutput(thinking, text), chunkCharacters)) {
        stopIfAborted(signal);
        const next = emitted + chunk;
        if (counted + (next.length - countedTo) * MOST_TOKENS_PER_CHARACTER + 1 > cap) {
          counted = estimateTokens(next);
          countedTo = next.length;
          if (counted > cap) {
            atCap = true;
            break;
          }
        }
        emitted = next;
        filter.push(chunk);
        await Promise.resolve();
      }
      // An abort raised by the last chunk's hooks: what the filter still holds is not sent either.
      stopIfAborted(signal);
      filter.flush();
      stopIfAborted(signal);

      const cut = atCap || (!call && behavior.ending === "cut");
      return {
        text: shown,
        ...(thought.trim() ? { thinking: thought.trim() } : {}),
        calls: [],
        finish: cut ? "cut" : shown.trim() ? "complete" : "empty",
        finishReason: cut ? "length" : "stop",
        usage: { inputTokens: requestTokens(request), outputTokens: estimateTokens(emitted) },
      };
    },
  };
}

const preset = (behavior: FakeBehavior): Readonly<FakeBehavior> => Object.freeze({ ...behavior });

/**
 * Named fakes. Each reproduces failures from the live test chats, as the roadmap's "Why" table lists
 * them; the names say what the fake does, never which model did it. Frozen: spread one to change a
 * switch, as in `{ ...fakeBehaviors.careful, ending: "cut" }`.
 */
export const fakeBehaviors = Object.freeze({
  /** The control, which reproduces no failure: it calls the tool in the JSON form, thinks briefly,
   *  and answers in the question's language with the number from the tool's result. */
  careful: preset({ tools: "calls", callFormat: "json", thinking: "short", numbers: "evidence" }),
  /** "It made no tool call of its own." "Every number it gave on a typed file question was invented:
   *  7,800 (the revenue on the preview's second line) instead of 909,530." "It answered a Hebrew
   *  question in English." And replies that "began with a sentence copied from the prompt". */
  previewReader: preset({ tools: "never", numbers: "preview", language: "english", copiesPrompt: true }),
  /** "It thought until the token limit and never answered", and chats that "stopped after about 95 s
   *  of thinking": thinking that never closes and never repeats, in a template that opens thinking.
   *  Its calls are in the XML form. */
  endlessThinker: preset({ callFormat: "xml", thinking: "endless", opensThinking: true }),
  /** "No answer in 4 chats: 2 repetition loops": thinking that repeats one sentence until the limit. */
  looper: preset({ thinking: "loop", opensThinking: true }),
  /** "2 replies began with a sentence copied from the prompt; one of them passed only because its
   *  leaked reasoning held the right number": it quotes </think> inside its thinking, so the thinking
   *  after the quote streams as text until its real </think>. */
  closeQuoter: preset({ thinking: "quotes-close", opensThinking: true }),
  /** "A broken tool call it wrote was silently dropped": its calls are JSON with an unclosed brace. */
  brokenCaller: preset({ callFormat: "broken-json" }),
  /** Replies cut off at the token limit (in the test chats, a leaked thought cut off at the limit
   *  passed the grader): it stops half way through its answer. */
  cutOff: preset({ ending: "cut" }),
  /** A call in a form other than our JSON, which the harness does not read: like the broken call that
   *  "was silently dropped", it never runs, and its text becomes the answer. */
  oddCaller: preset({ callFormat: "function-tag" }),
  /** "It made no tool call of its own", and nothing else: it answers from what it was shown, with the
   *  number of a tool result the harness put in front of it, else with none. */
  nonCaller: preset({ tools: "never" }),
}) satisfies Readonly<Record<string, FakeBehavior>>;
