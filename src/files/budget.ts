import type { Budget } from "./types.js";

/** Defaults tailored for small in-browser and local LLMs (8K context, 5,000-token inline threshold). */
export const DEFAULT_BROWSER_BUDGET: Budget = {
  inlineTokens: 5_000,
  contextTokens: 8_192,
  reservedTokens: 2_048,
  toolResultCharacters: 3_200,
  mapChunkTokens: 3_500,
  maxMapChunks: 20,
  maxRequestBytes: 2_000_000,
};

export type ModelLimits = {
  contextTokens?: number | undefined;
  maxRequestBytes?: number | undefined;
};

const FIELDS = Object.keys(DEFAULT_BROWSER_BUDGET) as Array<keyof Budget>;

/** Validates and extracts defined positive finite numeric fields from a partial budget. */
export function givenBudget(budget: Partial<Budget> | undefined): Partial<Budget> {
  const given: Partial<Budget> = {};
  for (const field of FIELDS) {
    const value = budget?.[field];
    if (value === undefined) continue;
    if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
      throw new Error(`budget.${field} must be a positive finite number, got ${String(value)}.`);
    }
    given[field] = Math.trunc(value);
  }
  return given;
}

/**
 * Resolves a complete `Budget` from optional overrides and model capability limits.
 * Preserves `DEFAULT_BROWSER_BUDGET` (including `inlineTokens: 5_000`) at default 8,192 context,
 * while safely scaling fields down if `limits` impose a smaller context window.
 */
export function resolveBudget(budget?: Partial<Budget>, limits?: ModelLimits): Budget {
  const given = givenBudget(budget);
  const lowest = (own: number, limit: number | undefined) =>
    typeof limit === "number" && Number.isFinite(limit) && limit > 0 ? Math.min(own, Math.trunc(limit)) : own;

  const baseContext = given.contextTokens ?? DEFAULT_BROWSER_BUDGET.contextTokens;
  const contextTokens = lowest(baseContext, limits?.contextTokens);
  const maxRequestBytes = lowest(
    given.maxRequestBytes ?? DEFAULT_BROWSER_BUDGET.maxRequestBytes,
    limits?.maxRequestBytes,
  );

  const fitted = contextTokens < baseContext;
  const half = Math.max(1, Math.floor(contextTokens / 2));
  const fit = (value: number | undefined, most: number) =>
    value === undefined ? undefined : fitted ? Math.min(value, most) : value;

  const reservedTokens =
    fit(given.reservedTokens, half) ??
    Math.min(DEFAULT_BROWSER_BUDGET.reservedTokens, Math.max(1, Math.floor(contextTokens / 4)));

  const availableForInline = Math.max(1, contextTokens - reservedTokens);
  const inlineTokens =
    fit(given.inlineTokens, availableForInline) ??
    Math.min(DEFAULT_BROWSER_BUDGET.inlineTokens, availableForInline);

  const mapChunkTokens =
    fit(given.mapChunkTokens, Math.max(1, contextTokens - 512)) ??
    Math.min(DEFAULT_BROWSER_BUDGET.mapChunkTokens, Math.max(1, Math.floor(contextTokens * 0.45)));

  const resolved: Budget = {
    contextTokens,
    maxRequestBytes,
    inlineTokens,
    reservedTokens,
    mapChunkTokens,
    maxMapChunks: given.maxMapChunks ?? DEFAULT_BROWSER_BUDGET.maxMapChunks,
    toolResultCharacters:
      fit(given.toolResultCharacters, Math.max(800, contextTokens)) ??
      (fitted
        ? Math.min(DEFAULT_BROWSER_BUDGET.toolResultCharacters, Math.max(800, Math.round(contextTokens * 0.4)))
        : DEFAULT_BROWSER_BUDGET.toolResultCharacters),
  };

  if (resolved.reservedTokens >= resolved.contextTokens) {
    throw new Error(
      `budget.reservedTokens (${resolved.reservedTokens}) must be smaller than budget.contextTokens (${resolved.contextTokens}).`,
    );
  }
  if (resolved.mapChunkTokens >= resolved.contextTokens) {
    throw new Error(
      `budget.mapChunkTokens (${resolved.mapChunkTokens}) must be smaller than budget.contextTokens (${resolved.contextTokens}).`,
    );
  }
  return resolved;
}
