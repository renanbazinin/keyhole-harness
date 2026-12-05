/**
 * Shared helpers for splitting reasoning/thinking (`<think>...</think>`) from final answer text
 * in both batch replies and token-by-token streaming (SSE & WebGPU).
 */

export function stripThinkTags(text: string): string {
  return text
    .replace(/<think>[\s\S]*?<\/think>\s*/gi, "")
    .replace(/<\/?think>/gi, "")
    .trimStart();
}

export function extractThinkingAndText(
  raw: string,
  options: { startInsideThink?: boolean } = {},
): { thinking: string; text: string } {
  let source = raw ?? "";
  if (options.startInsideThink && !/^\s*<think>/i.test(source)) {
    source = `<think>${source}`;
  } else if (!options.startInsideThink) {
    const lower = source.toLowerCase();
    const closeIdx = lower.indexOf("</think>");
    const openIdx = lower.indexOf("<think>");
    if (closeIdx !== -1 && (openIdx === -1 || closeIdx < openIdx)) {
      source = `<think>${source}`;
    }
  }
  const thoughts: string[] = [];

  // Extract complete <think>...</think> blocks
  let remainder = source.replace(/<think>([\s\S]*?)<\/think>/gi, (_match, inner: string) => {
    const trimmed = inner.replace(/<\/?think>/gi, "").trim();
    if (trimmed) thoughts.push(trimmed);
    return "";
  });

  // Handle unclosed trailing <think>... (e.g. cut off at output limit)
  const openIdx = remainder.toLowerCase().indexOf("<think>");
  if (openIdx !== -1) {
    const tail = remainder.slice(openIdx + 7).replace(/<\/?think>/gi, "").trim();
    if (tail) thoughts.push(tail);
    remainder = remainder.slice(0, openIdx);
  }

  return {
    thinking: thoughts.join("\n\n"),
    text: remainder.replace(/<\/?think>/gi, "").trimStart(),
  };
}

export type ThinkStreamFilterOptions = {
  startInsideThink?: boolean;
  onImplicitThinkClose?: () => void;
};

export type ThinkStreamFilter = {
  push(chunk: string): void;
  flush(): void;
};

function partialTagTailIndex(lower: string, tags: readonly string[]): number {
  const lastLt = lower.lastIndexOf("<");
  if (lastLt === -1) return -1;
  const tail = lower.slice(lastLt);
  for (const tag of tags) {
    if (tail.length < tag.length && tag.startsWith(tail)) {
      return lastLt;
    }
  }
  return -1;
}

/**
 * Splits incoming streamed deltas into `onThinking` (inside `<think>...</think>`)
 * and `onText` (outside `<think>...</think>`), handling split chunks, pre-opened
 * prompt templates (`startInsideThink`), and implicit closing `</think>` tags.
 */
export function createThinkStreamFilter(
  onText: (delta: string) => void,
  onThinking?: (delta: string) => void,
  options: ThinkStreamFilterOptions = {},
): ThinkStreamFilter {
  let insideThink = Boolean(options.startInsideThink);
  let pending = "";
  let emittedThinkingBefore = false;

  const emitThinking = (chunk: string) => {
    if (!chunk || !onThinking) return;
    emittedThinkingBefore = true;
    onThinking(chunk);
  };

  return {
    push(chunk: string) {
      if (!chunk) return;
      pending += chunk;

      while (pending.length > 0) {
        const lower = pending.toLowerCase();
        if (insideThink) {
          const openIdx = lower.indexOf("<think>");
          const closeIdx = lower.indexOf("</think>");
          if (openIdx !== -1 && (closeIdx === -1 || openIdx < closeIdx)) {
            emitThinking(pending.slice(0, openIdx));
            pending = pending.slice(openIdx + 7).replace(/^\s+/, "");
            continue;
          }
          if (closeIdx === -1) {
            const tailIdx = partialTagTailIndex(lower, ["<think>", "</think>"]);
            if (tailIdx !== -1) {
              emitThinking(pending.slice(0, tailIdx));
              pending = pending.slice(tailIdx);
              break;
            }
            emitThinking(pending);
            pending = "";
            break;
          }
          emitThinking(pending.slice(0, closeIdx));
          pending = pending.slice(closeIdx + 8).replace(/^\s+/, "");
          insideThink = false;
          if (emittedThinkingBefore) {
            emitThinking("\n\n");
            emittedThinkingBefore = false;
          }
        } else {
          const openIdx = lower.indexOf("<think>");
          const closeIdx = lower.indexOf("</think>");
          if (closeIdx !== -1 && (openIdx === -1 || closeIdx < openIdx)) {
            const before = pending.slice(0, closeIdx);
            if (before) onText(before);
            pending = pending.slice(closeIdx + 8).replace(/^\s+/, "");
            options.onImplicitThinkClose?.();
            continue;
          }
          if (openIdx === -1) {
            const tailIdx = partialTagTailIndex(lower, ["<think>", "</think>"]);
            if (tailIdx !== -1) {
              const safe = pending.slice(0, tailIdx);
              if (safe) onText(safe);
              pending = pending.slice(tailIdx);
              break;
            }
            onText(pending);
            pending = "";
            break;
          }
          const before = pending.slice(0, openIdx);
          if (before) onText(before);
          pending = pending.slice(openIdx + 7).replace(/^\s+/, "");
          insideThink = true;
        }
      }
    },
    flush() {
      if (!pending) return;
      if (insideThink) {
        emitThinking(pending.replace(/<\/?think>/gi, ""));
      } else {
        const cleaned = stripThinkTags(pending);
        if (cleaned) onText(cleaned);
      }
      pending = "";
    },
  };
}
