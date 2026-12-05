import type { ToolCall } from "./types.js";

/**
 * Attempts to repair common small-LLM JSON syntax errors:
 * - trailing commas before `}` or `]`
 * - single-quoted strings / keys
 * - unquoted object keys (`{ query: "ERROR" }`)
 * - Python literals (`True`, `False`, `None`)
 * - invalid backslash escapes
 */
export function repairJson(raw: string): { value: unknown; repaired: boolean } {
  const trimmed = raw.trim();
  try {
    return { value: JSON.parse(trimmed), repaired: false };
  } catch {
    // Fall through to lenient repair
  }

  let fixed = trimmed;

  // Replace Python literals outside quotes
  fixed = replaceOutsideStrings(fixed, (segment) =>
    segment
      .replace(/\bTrue\b/g, "true")
      .replace(/\bFalse\b/g, "false")
      .replace(/\bNone\b/g, "null"),
  );

  // Convert single-quoted strings to double-quoted strings
  fixed = convertSingleQuotesToDouble(fixed);

  // Quote unquoted object keys: `{ key:` or `, key:`
  fixed = replaceOutsideStrings(fixed, (segment) =>
    segment.replace(/([{,]\s*)([A-Za-z_$][\w$-]*)(\s*:)/g, '$1"$2"$3'),
  );

  // Remove trailing commas before `}` or `]`
  fixed = replaceOutsideStrings(fixed, (segment) => segment.replace(/,\s*([}\]])/g, "$1"));

  // Remove invalid backslash escapes inside strings
  fixed = fixed.replace(/\\(\\|["/bfnrt]|u[0-9a-fA-F]{4})|\\u[0-9a-fA-F]{0,3}|\\/g, (whole, esc) =>
    esc === undefined ? "" : whole,
  );

  return { value: JSON.parse(fixed), repaired: true };
}

function replaceOutsideStrings(input: string, transform: (segment: string) => string): string {
  let out = "";
  let segmentStart = 0;
  let inDouble = false;
  let inSingle = false;
  let escaped = false;

  for (let i = 0; i < input.length; i++) {
    const ch = input[i]!;
    if (escaped) {
      escaped = false;
      continue;
    }
    if ((inDouble || inSingle) && ch === "\\") {
      escaped = true;
      continue;
    }
    if (!inSingle && ch === '"') {
      if (!inDouble) {
        out += transform(input.slice(segmentStart, i));
        segmentStart = i;
        inDouble = true;
      } else {
        out += input.slice(segmentStart, i + 1);
        segmentStart = i + 1;
        inDouble = false;
      }
    } else if (!inDouble && ch === "'") {
      if (!inSingle) {
        out += transform(input.slice(segmentStart, i));
        segmentStart = i;
        inSingle = true;
      } else {
        out += input.slice(segmentStart, i + 1);
        segmentStart = i + 1;
        inSingle = false;
      }
    }
  }

  if (segmentStart < input.length) {
    const tail = input.slice(segmentStart);
    out += inDouble || inSingle ? tail : transform(tail);
  }
  return out;
}

function convertSingleQuotesToDouble(input: string): string {
  let out = "";
  let inDouble = false;
  let inSingle = false;
  let escaped = false;

  for (let i = 0; i < input.length; i++) {
    const ch = input[i]!;
    if (escaped) {
      out += ch;
      escaped = false;
      continue;
    }
    if ((inDouble || inSingle) && ch === "\\") {
      out += ch;
      escaped = true;
      continue;
    }
    if (!inSingle && ch === '"') {
      inDouble = !inDouble;
      out += ch;
    } else if (!inDouble && ch === "'") {
      inSingle = !inSingle;
      out += '"';
    } else if (inSingle && ch === '"') {
      out += '\\"';
    } else {
      out += ch;
    }
  }
  return out;
}

function normalizeParsedCall(
  obj: unknown,
  repaired: boolean,
  source: ToolCall["source"],
  index: number,
): ToolCall | undefined {
  if (obj === null || typeof obj !== "object" || Array.isArray(obj)) return undefined;
  const rec = obj as Record<string, unknown>;
  const rawName = rec.name ?? rec.tool ?? rec.function;
  const name =
    typeof rawName === "string"
      ? rawName.trim()
      : rawName && typeof rawName === "object" && typeof (rawName as { name?: unknown }).name === "string"
        ? (rawName as { name: string }).name.trim()
        : undefined;
  if (!name) return undefined;

  let rawArgs: unknown = rec.arguments ?? rec.args ?? rec.parameters ?? rec.input;
  if (rawArgs === undefined && rawName && typeof rawName === "object") {
    rawArgs = (rawName as { arguments?: unknown; args?: unknown }).arguments ?? (rawName as { args?: unknown }).args;
  }

  let wasRepaired = repaired;
  let args: Record<string, unknown> = {};
  let problem: string | undefined;

  if (typeof rawArgs === "string") {
    const trimmed = rawArgs.trim();
    if (trimmed) {
      try {
        const parsed = repairJson(trimmed);
        if (parsed.repaired) wasRepaired = true;
        if (parsed.value !== null && typeof parsed.value === "object" && !Array.isArray(parsed.value)) {
          args = parsed.value as Record<string, unknown>;
        } else {
          problem = "Tool arguments JSON must be an object.";
        }
      } catch (err) {
        problem = `Invalid JSON arguments: ${err instanceof Error ? err.message : String(err)}`;
      }
    }
  } else if (rawArgs !== null && typeof rawArgs === "object" && !Array.isArray(rawArgs)) {
    args = rawArgs as Record<string, unknown>;
  }

  const id = typeof rec.id === "string" && rec.id ? rec.id : `call_${Date.now()}_${index}`;
  return {
    id,
    name,
    args,
    ...(wasRepaired ? { repaired: true } : {}),
    ...(problem ? { problem } : {}),
    source,
  };
}

function extractBalancedJsonObjects(text: string): Array<{ raw: string; start: number; end: number }> {
  const found: Array<{ raw: string; start: number; end: number }> = [];
  let depth = 0;
  let start = -1;
  let inDouble = false;
  let inSingle = false;
  let escaped = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!;
    if (escaped) {
      escaped = false;
      continue;
    }
    if ((inDouble || inSingle) && ch === "\\") {
      escaped = true;
      continue;
    }
    if (!inSingle && ch === '"') {
      inDouble = !inDouble;
      continue;
    }
    if (!inDouble && ch === "'") {
      inSingle = !inSingle;
      continue;
    }
    if (inDouble || inSingle) continue;

    if (ch === "{") {
      if (depth === 0) start = i;
      depth++;
    } else if (ch === "}" && depth > 0) {
      depth--;
      if (depth === 0 && start !== -1) {
        found.push({ raw: text.slice(start, i + 1), start, end: i + 1 });
        start = -1;
      }
    }
  }
  return found;
}

export type ParsedToolCallsResult = {
  calls: ToolCall[];
  cleanedText: string;
};

/**
 * Resilient small-LLM tool-call parser:
 * 1. Normalizes native tool calls if supplied.
 * 2. Extracts `<tool_call>...</tool_call>` blocks.
 * 3. Extracts fenced ```json / ```tool_call blocks.
 * 4. Extracts inline JSON tool objects (`{ "name": ..., "arguments": ... }`) when no native/tagged calls were found.
 * Applies lenient JSON repair (trailing commas, single quotes, unquoted keys) and flags `repaired: true`.
 */
export function parseToolCallsFromText(
  text: string,
  nativeCalls?: readonly ToolCall[],
): ParsedToolCallsResult {
  if (nativeCalls && nativeCalls.length > 0) {
    const normalized = nativeCalls.map((c, idx) => {
      const rawArgs = (c as { rawArgs?: unknown }).rawArgs;
      if (c.problem && typeof rawArgs === "string") {
        try {
          const parsed = repairJson(rawArgs);
          if (parsed.value && typeof parsed.value === "object" && !Array.isArray(parsed.value)) {
            return {
              ...c,
              id: c.id ?? `call_${idx + 1}`,
              args: parsed.value as Record<string, unknown>,
              problem: undefined,
              repaired: true,
              source: c.source ?? ("native" as const),
            };
          }
        } catch {
          // keep problem
        }
      }
      return {
        ...c,
        id: c.id ?? `call_${idx + 1}`,
        source: c.source ?? ("native" as const),
      };
    });
    return { calls: normalized, cleanedText: text };
  }

  if (!text) return { calls: [], cleanedText: "" };

  const calls: ToolCall[] = [];
  const removals: Array<[number, number]> = [];
  let idx = 0;

  const parseBlock = (payload: string, source: ToolCall["source"], start: number, end: number) => {
    const trimmed = payload.trim();
    if (!trimmed) return false;
    try {
      const { value, repaired } = repairJson(trimmed);
      const list = Array.isArray(value) ? value : [value];
      let added = false;
      for (const item of list) {
        const call = normalizeParsedCall(item, repaired, source, ++idx);
        if (call) {
          calls.push(call);
          added = true;
        }
      }
      if (added) removals.push([start, end]);
      return added;
    } catch {
      // Try scanning balanced objects inside the payload
      let added = false;
      for (const obj of extractBalancedJsonObjects(trimmed)) {
        try {
          const { value, repaired } = repairJson(obj.raw);
          const call = normalizeParsedCall(value, repaired, source, ++idx);
          if (call) {
            calls.push(call);
            added = true;
          }
        } catch {
          // ignore malformed fragment
        }
      }
      if (added) removals.push([start, end]);
      return added;
    }
  };

  // 1. <tool_call>...</tool_call> (and unclosed <tool_call> at end)
  const xmlRegex = /<tool_call>\s*([\s\S]*?)(?:<\/tool_call>|$)/gi;
  for (const match of text.matchAll(xmlRegex)) {
    const start = match.index ?? 0;
    const end = start + match[0].length;
    const added = parseBlock(match[1] ?? "", "xml_tag", start, end);
    if (!added) {
      removals.push([start, end]);
    }
  }

  // 2. Fenced ```json ... ``` or ```tool_call ... ``` blocks (skip regions already matched)
  const fencedRegex = /```(?:json|tool_call|tool|javascript|js)?\s*\n([\s\S]*?)```/gi;
  for (const match of text.matchAll(fencedRegex)) {
    const start = match.index ?? 0;
    const end = start + match[0].length;
    if (removals.some(([rStart, rEnd]) => start < rEnd && rStart < end)) continue;
    parseBlock(match[1] ?? "", "fenced_json", start, end);
  }

  // 3. Raw inline JSON objects if still no calls found
  if (calls.length === 0) {
    for (const obj of extractBalancedJsonObjects(text)) {
      if (/"?(?:name|tool)"?\s*:/.test(obj.raw)) {
        parseBlock(obj.raw, "raw_json", obj.start, obj.end);
      }
    }
  }

  if (removals.length === 0) {
    return { calls, cleanedText: text };
  }

  removals.sort((a, b) => a[0] - b[0]);
  let cleaned = "";
  let cursor = 0;
  for (const [start, end] of removals) {
    if (start > cursor) cleaned += text.slice(cursor, start);
    cursor = Math.max(cursor, end);
  }
  if (cursor < text.length) cleaned += text.slice(cursor);

  return { calls, cleanedText: cleaned.trim() };
}
