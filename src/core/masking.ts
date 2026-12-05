import { sliceWhole } from "./text-utils.js";
import { estimateTokens } from "./tokens.js";
import type { ModelMessage, ModelToolRound, ToolCall, ToolResult } from "./types.js";

const SMALL_RESULT_CHARACTERS = 450;

/**
 * The stand-in for a tool that has no rule of its own: a pointer that says the result was shown.
 * Undefined (leave the result as it is) for errors, earlier stand-ins, results under 450 characters,
 * and when the stand-in would not be shorter.
 */
export function defaultStandIn(_call: ToolCall, result: ToolResult): ToolResult | undefined {
  if (typeof result.error === "string" || result.dropped === true) return undefined;
  const serialized = JSON.stringify(result);
  if (serialized.length < SMALL_RESULT_CHARACTERS) return undefined;
  const stub: ToolResult = {
    dropped: true,
    note: "Masked stand-in: tool result omitted to save context tokens.",
  };
  return JSON.stringify(stub).length < serialized.length ? stub : undefined;
}

/**
 * The plain cut: `result` itself when its JSON fits in `limit` characters, else the start of its
 * JSON, cut by steps of 0.82 until it fits (or the size is at most 100).
 */
export function plainCut(result: ToolResult, limit: number): ToolResult {
  if (JSON.stringify(result).length <= limit) return result;
  const serialized = JSON.stringify(result);
  let size = limit;
  let cut: ToolResult;
  do {
    size = Math.floor(size * 0.82);
    cut = {
      truncated: true,
      partial: sliceWhole(serialized, size),
      note: "Result cut to size limit. Request a narrower range.",
    };
  } while (JSON.stringify(cut).length > limit && size > 100);
  return cut;
}

/**
 * Replaces tool results in rounds older than the latest `keepFullRounds` with the stand-ins that
 * `standInOf` gives. Never mutates the original array or round objects.
 */
export function maskRounds(
  messages: readonly ModelMessage[],
  keepFullRounds: number,
  standInOf: (call: ToolCall, result: ToolResult) => ToolResult | undefined,
): {
  messages: ModelMessage[];
  roundsMasked: number;
  tokensFreed: number;
  maskedRoundIndices: Set<number>;
} {
  const roundIndices: number[] = [];
  for (let i = 0; i < messages.length; i++) {
    if (messages[i]!.role === "tools") roundIndices.push(i);
  }

  const keep = Math.max(0, Math.trunc(keepFullRounds));
  const cutoff = Math.max(0, roundIndices.length - keep);
  const indicesToMask = new Set(roundIndices.slice(0, cutoff));

  if (indicesToMask.size === 0) {
    return {
      messages: [...messages],
      roundsMasked: 0,
      tokensFreed: 0,
      maskedRoundIndices: new Set(),
    };
  }

  let roundsMasked = 0;
  let tokensFreed = 0;
  const maskedRoundIndices = new Set<number>();

  const out = messages.map((msg, idx): ModelMessage => {
    if (!indicesToMask.has(idx) || msg.role !== "tools") return msg;
    const round = msg as ModelToolRound;
    let changed = false;
    let savedThisRound = 0;

    const newAnswers = round.answers.map((ans) => {
      const stub = standInOf(ans.call, ans.result);
      if (!stub) return ans;
      const beforeTok = estimateTokens(JSON.stringify(ans.result));
      const afterTok = estimateTokens(JSON.stringify(stub));
      if (afterTok >= beforeTok) return ans;
      changed = true;
      savedThisRound += beforeTok - afterTok;
      return { call: ans.call, result: stub };
    });

    if (!changed) return msg;
    roundsMasked++;
    tokensFreed += savedThisRound;
    maskedRoundIndices.add(idx);
    // Drop `raw` so provider-formatted messages are rebuilt with masked answers
    return { role: "tools", calls: round.calls, answers: newAnswers };
  });

  return { messages: out, roundsMasked, tokensFreed, maskedRoundIndices };
}
