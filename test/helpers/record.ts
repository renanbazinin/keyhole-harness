// Records everything one askWithHarness call does, in one ordered list per ask, for the golden
// files: every event when it is emitted, every model call, every onText and onThinking call,
// every store call, every run of a toy tool, then the outcome.
import { afterEach, beforeEach, expect, vi } from "vitest";
import {
  askWithHarness,
  type AskOptions,
  type AskResult,
  type DocumentStore,
  type HarnessEvent,
} from "../../src/index.js";
import { scriptedModel, type RecordedSend, type ScriptedModelOptions, type ScriptedStep } from "../../src/testing/index.js";
import { capture, hash, plain, renderFile, type Line } from "./golden.js";

/** Every ask starts at this time; the clock then moves 1 ms at each recorded line. */
export const START = 1_750_000_000_000;
let now = START;
const tick = () => vi.setSystemTime(++now);

/** A fixed clock for Date only; timers stay real. Call at the top of a test file. */
export function fakeDate(): void {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(START);
  });
  afterEach(() => {
    vi.useRealTimers();
  });
}

let running: ((text: string, ...values: unknown[]) => void) | undefined;

/** Adds a line to the record of the ask that is running. For scripts and toy tools. */
export function note(text: string, ...values: unknown[]): void {
  running?.(text, ...values);
}

const types = (given: Record<string, string>) =>
  Object.entries(given)
    .map(([key, type]) => `${key}:${type}`)
    .join(",");

function recordingStore(inner: DocumentStore): DocumentStore {
  return {
    put: (document) => (note("store.put", document.meta.id), inner.put(document)),
    get: (id) => (note("store.get", id), inner.get(id)),
    getMeta: (id) => (note("store.getMeta", id), inner.getMeta(id)),
    readLines: (id, from, to) => (note("store.readLines", id, from, to), inner.readLines(id, from, to)),
    list: () => (note("store.list"), inner.list()),
    delete: (id) => (note("store.delete", id), inner.delete(id)),
    clear: async () => (note("store.clear"), inner.clear?.()),
  };
}

const cutOf = (event: HarnessEvent) =>
  new Map<object, string>(
    event.type === "complete"
      ? [[event.result, "<result>"]]
      : event.type === "error" && event.partial
        ? [[event.partial, "<partial>"]]
        : [],
  );

// The result and the partial hold the event list, which holds them: leave that list out.
const jsonOf = (event: HarnessEvent) =>
  JSON.stringify(event, (key, value: unknown) => (key === "events" ? undefined : value));

/** The identities every ask keeps between its events and its result (or unreturned partial). */
function checkIdentities(final: AskResult, events: readonly HarnessEvent[]): void {
  expect(final.events.length).toBe(events.length);
  final.events.forEach((event, at) => expect(event).toBe(events[at]));
  const snapshots: unknown[] = [];
  const steps: unknown[] = [];
  for (const event of events) {
    if (event.type === "plan") expect(event.plan).toBe(final.plan);
    if (event.type === "citations_verified") expect(event.report).toBe(final.citations);
    if (event.type === "token_budget") snapshots.push(event.snapshot);
    if (event.type === "tool_call_end") steps.push(event.step);
    if (event.type === "coverage_update") {
      expect(event.coverage).not.toBe(final.coverage);
      expect(Object.keys(event.coverage)).toEqual(Object.keys(final.coverage));
      for (const id of Object.keys(final.coverage)) expect(event.coverage[id]).toBe(final.coverage[id]);
    }
  }
  for (const snapshot of final.budgetSnapshots) expect(snapshots.includes(snapshot)).toBe(true);
  expect(final.steps.length).toBe(steps.length);
  final.steps.forEach((step, at) => expect(step).toBe(steps[at]));
}

/** Every object that is reachable in more than one place, as lines of paths to it. */
function sharedObjects(events: readonly HarnessEvent[], final: AskResult | undefined, finalName: string): string[] {
  const seen = new Map<object, string[]>();
  events.forEach((event, at) => seen.set(event, [`e${at + 1}`]));
  if (final) seen.set(final, [finalName]);
  const walk = (value: unknown, path: string): void => {
    if (value === null || typeof value !== "object") return;
    const paths = seen.get(value);
    if (paths) paths.push(path);
    else {
      seen.set(value, [path]);
      inside(value, path);
    }
  };
  const inside = (value: object, path: string): void => {
    for (const [key, item] of Object.entries(value)) {
      // result.events is checked on its own: the same event objects, in order.
      if (value === final && key === "events") continue;
      walk(item, Array.isArray(value) ? `${path}[${key}]` : `${path}.${key}`);
    }
  };
  events.forEach((event, at) => inside(event, `e${at + 1}`));
  if (final) inside(final, finalName);
  return [...seen.values()].filter((paths) => paths.length > 1).map((paths) => `same: ${paths.join(" ")}`);
}

export type AskExtras = {
  /** Options of the scripted model: capabilities, generateText. */
  model?: ScriptedModelOptions;
  /** Which listeners the ask gets: onEvent, onText and onThinking (default), onEvent only, none. */
  listeners?: "all" | "events" | "none";
  /** Wording of the JavaScript engine, to keep out of the file. */
  scrub?: readonly string[];
  /** Another way into the loop than askWithHarness itself. */
  via?: (options: AskOptions) => Promise<AskResult>;
};

/** Collects the asks of one scenario group and compares them with test/golden/<name>.txt. */
export function group(name: string) {
  const lines: (Line | string)[] = [];
  const totals = { asks: 0, requests: 0, events: 0 };

  return {
    async ask(
      label: string,
      script: readonly ScriptedStep[],
      options: Omit<AskOptions, "model" | "onEvent" | "onText" | "onThinking">,
      extras: AskExtras = {},
    ): Promise<{ result?: AskResult; error?: unknown; requests: RecordedSend[] }> {
      const { scrub } = extras;
      const entries: Line[] = [];
      const say = (text: string, ...values: unknown[]) => {
        entries.push({ text, values: values.map((value) => capture(value, { scrub })) });
        tick();
      };
      now = START - 1;
      tick();
      running = say;

      const live: HarnessEvent[] = [];
      const emitted: unknown[] = [];
      const jsons: string[] = [];
      const onEvent = (event: HarnessEvent) => {
        // Which earlier events read differently now than at the previous emission, and a hash of
        // all of them as they read now.
        const changed: string[] = [];
        live.forEach((earlier, at) => {
          const json = jsonOf(earlier);
          if (json !== jsons[at]) changed.push(`e${at + 1}`);
          jsons[at] = json;
        });
        const before = hash(jsons.join("\n"));
        live.push(event);
        jsons.push(jsonOf(event));
        const copy = capture(event, { cut: cutOf(event), scrub });
        emitted.push(copy);
        entries.push({
          text: `e${live.length} before=${before}${changed.length > 0 ? ` changed=${changed.join(",")}` : ""}`,
          values: [copy],
        });
        tick();
      };

      const scripted = scriptedModel(script, {
        ...extras.model,
        onSend: (record) =>
          say(
            `send ${scripted.requests.length} keys=${record.keys.join(",")} hooks=${types(record.hooks)} this=${record.onModel ? "model" : "other"}`,
            record.request,
          ),
        onGenerateText: (record) =>
          say(
            `generateText ${scripted.generateCalls.length} keys=${record.keys.join(",")} hooks=${types(record.hooks)} this=${record.onModel ? "model" : "other"}`,
            record.request,
          ),
      });

      // What the caller handed over must read the same after the ask.
      const given = () =>
        plain(
          capture({
            messages: options.messages,
            documentIds: options.documentIds,
            budget: options.budget,
            limits: options.limits,
            declarations: options.extraTools?.map((extra) => extra.declaration),
            capabilities: scripted.model.capabilities,
          }),
        );
      const givenBefore = given();

      const listeners = extras.listeners ?? "all";
      let result: AskResult | undefined;
      let error: unknown;
      let threw = false;
      try {
        result = await (extras.via ?? askWithHarness)({
          ...options,
          store: recordingStore(options.store),
          model: scripted.model,
          ...(listeners !== "none" ? { onEvent } : {}),
          ...(listeners === "all"
            ? { onText: (delta) => say("onText", delta), onThinking: (delta) => say("onThinking", delta) }
            : {}),
        });
      } catch (caught) {
        threw = true;
        error = caught;
      }
      running = undefined;
      expect(given()).toBe(givenBefore);

      // Without a listener the events are known only from the result.
      const events = listeners === "none" && result ? result.events : live;
      const last = events.at(-1);
      // When the ask threw: the partial of its error event, or else a result it had completed.
      const complete = events.find((event) => event.type === "complete");
      const unreturned =
        last?.type === "error" && last.partial ? last.partial : complete?.type === "complete" ? complete.result : undefined;
      const final = result ?? unreturned;
      const holderAt = events.findIndex(
        (event) => (event.type === "complete" && event.result === final) || (event.type === "error" && event.partial === final),
      );
      const holderIs = events[holderAt]?.type === "complete" ? "result" : "partial";
      const finalName = result ? "result" : holderIs;
      if (result) {
        if (last?.type === "complete") expect(last.result).toBe(result);
        else if (last?.type === "error") expect(last.partial).toBe(result);
        else expect.fail("an ask returned without a complete or an error event");
      }
      if (final) checkIdentities(final, events);

      if (threw) {
        const scriptedAt = script.findIndex((step) => typeof step !== "function" && step.throw === error);
        const source =
          scriptedAt >= 0
            ? `the error of scripted reply ${scriptedAt + 1}`
            : options.signal?.reason === error
              ? "the reason of the signal"
              : "another value";
        const thrown = (error ?? {}) as Record<string, unknown>;
        const shown =
          error !== null && typeof error === "object"
            ? { name: thrown.name, message: thrown.message, kind: thrown.kind }
            : { thrown: error };
        entries.push({ text: `threw (${source})`, values: [capture(shown, { scrub })] });
      }
      if (final) {
        const holder = `${holderIs} of e${holderAt + 1}`;
        entries.push({
          text: result ? `returned (the ${holder})` : `not returned (the ${holder})`,
          values: [capture(final, { cut: new Map([[final.events, `<e1..e${events.length}>`]]), scrub })],
        });
      }
      events.forEach((event, at) => {
        const copy = capture(event, { cut: cutOf(event), scrub });
        if (listeners === "none") entries.push({ text: `e${at + 1} read from the result`, values: [copy] });
        else if (plain(copy) !== plain(emitted[at])) entries.push({ text: `e${at + 1} at the end`, values: [copy] });
      });
      const counts = `${scripted.requests.length} requests, ${events.length} events, ${scripted.left()} scripted replies left`;
      lines.push(`== ${label}`, ...entries, ...sharedObjects(events, final, finalName), `counts: ${counts}`, "");
      totals.asks++;
      totals.requests += scripted.requests.length;
      totals.events += events.length;
      return { result, error, requests: scripted.requests };
    },

    /** Compares the whole record with the golden file, byte for byte. */
    async end(): Promise<void> {
      lines.push(`totals: ${totals.asks} asks, ${totals.requests} requests, ${totals.events} events`);
      // The path is taken from the test file, which is in test/.
      await expect(renderFile(name, lines)).toMatchFileSnapshot(`./golden/${name}.txt`);
    },
  };
}
