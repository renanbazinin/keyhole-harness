import type { ExtraToolDefinition, ToolResult } from "../harness/types.js";
import { runJsInSandbox } from "./sandbox.js";

/** A tool the user wrote in JavaScript: its code runs in the sandbox with the argument as `input`. */
export type CustomToolSpec = {
  id: string;
  name: string;
  description: string;
  argName: string;
  argDescription: string;
  code: string;
  enabled: boolean;
};

const VALID_TOOL_NAME = /^[a-z][a-z0-9_]{1,40}$/;

export function isValidCustomToolName(name: string): boolean {
  return VALID_TOOL_NAME.test(name.trim());
}

/**
 * Converts enabled Nerd-Mode `CustomToolSpec` definitions into `ExtraToolDefinition`s
 * backed by the isolated Blob Web Worker JS sandbox.
 */
export function buildCustomExtraTools(specs: readonly CustomToolSpec[]): ExtraToolDefinition[] {
  const out: ExtraToolDefinition[] = [];
  const seen = new Set<string>();

  for (const spec of specs) {
    if (!spec.enabled) continue;
    const name = spec.name.trim();
    if (!isValidCustomToolName(name) || seen.has(name)) continue;
    seen.add(name);

    const argName = spec.argName.trim() || "input";
    const description =
      spec.description.trim() || `Custom browser sandbox tool ${name}.`;
    const argDescription =
      spec.argDescription.trim() || `Input value passed as \`input\` to ${name}.`;

    out.push({
      declaration: {
        name,
        description,
        parameters: {
          type: "object",
          properties: {
            [argName]: {
              type: "string",
              description: argDescription,
            },
          },
          required: [argName],
        },
      },
      describe(args) {
        const val = typeof args[argName] === "string" ? args[argName] : JSON.stringify(args[argName] ?? "");
        const preview = val.length > 44 ? `${val.slice(0, 44)}...` : val;
        return `Custom tool ${name}(${argName}=${preview})`;
      },
      async execute(args, ctx): Promise<ToolResult> {
        const rawInput = args[argName] ?? args.input ?? "";
        const serializedArgs = JSON.stringify(args);
        const serializedInput = JSON.stringify(rawInput);
        const wrappedCode = [
          `const input = ${serializedInput};`,
          `const args = ${serializedArgs};`,
          spec.code,
        ].join("\n");

        const res = await runJsInSandbox(wrappedCode, {
          timeoutMs: 2_000,
          signal: ctx.signal,
        });

        if (!res.ok) {
          return {
            ok: false,
            error: res.error ?? `Custom tool ${name} failed.`,
            logs: res.logs,
            durationMs: res.durationMs,
          };
        }

        return {
          ok: true,
          tool: name,
          result: res.result ?? null,
          logs: res.logs,
          durationMs: res.durationMs,
        };
      },
    });
  }

  return out;
}
