# keyhole-harness

Runs a chat question through a model with tools, and keeps every request inside the model's
context window, however small. For the browser and Node.

Content that fits goes into the prompt whole. Content that does not fit becomes a short card (name,
size, outline), and the model reaches the rest with exact tools: search, read a line range,
aggregate a table.

**Status: 0.1.0-alpha, not published.** The code is the harness of
[TinyHarness Studio](https://github.com/renanbazinin/tiny-harness-studio) (commit `12757f9`), moved
into a package with no change in behaviour. The API will change before 0.1.0.

## Use

```ts
import { askWithHarness, ingestDocument, MemoryDocumentStore } from "keyhole-harness";
import { createOpenAiAdapter } from "keyhole-harness/openai";

const store = new MemoryDocumentStore();
const log = await ingestDocument({ name: "server.log", text: logText });
await store.put(log);

const result = await askWithHarness({
  store,
  model: createOpenAiAdapter({ baseUrl: "http://localhost:11434/v1", model: "your-model", contextTokens: 4096 }),
  documentIds: [log.meta.id],
  messages: [{ role: "user", text: "Which error is the most frequent?" }],
  onText: (delta) => console.log(delta),
});

console.log(result.text);
```

The package keeps nothing between questions: send the conversation with each question.

## Entry points

| Import | What | State |
| --- | --- | --- |
| `keyhole-harness` | The core loop (`createHarness`, plugins, events), and everything of `keyhole-harness/files` | Seeded |
| `keyhole-harness/openai` | Adapter for servers that speak the OpenAI API (Ollama, LM Studio, llama.cpp, OpenRouter, OpenAI) | Seeded |
| `keyhole-harness/webllm` | Adapter for models on the GPU in the browser. Needs the optional peer `@mlc-ai/web-llm` | Seeded |
| `keyhole-harness/sandbox` | `run_js_sandbox` and custom JS tools, in a Web Worker | Seeded |
| `keyhole-harness/files` | File tools as a plugin (`files()`), the budget, and `askWithHarness` | Seeded |
| `keyhole-harness/testing` | A scripted fake model, and fake models made from behaviors (`fakeModel`) | New |
| `keyhole-harness/large-files` | Node bridge to `llm-large-files` | Empty |
| `keyhole-harness/web` | `web_search` and `web_fetch` as a plugin, with fetchers and search providers for the browser and Node | New |
| `keyhole-harness/memory` | Notes with `remember` and `recall` | Empty |

### Web

```ts
import { web, directFetch, keylessSearch } from "keyhole-harness/web";

await askWithHarness({
  ...question,
  plugins: [web({ searchProvider: keylessSearch(), fetchImpl: directFetch(), approveUrl: (url) => confirm(url) })],
});
```

`web()` offers `web_search` when given a `searchProvider` and `web_fetch` when given a `fetchImpl`.
A page that fits comes back whole; a longer one goes into the question's store and comes back as a
card, which the model reads with `search_document` and `read_document`, together with the passage
that best matches the call's `query` (or, without one, the user's question): a small model often
makes one call and answers. Every result with web text
carries `untrusted: true`, and the system text tells the model not to follow instructions in it.
`approveUrl` is asked before each new URL. Pages are capped at 2 MB and 20 s by default.

The system text gives today's date. When the model has `generateText`, it is first asked whether
the message needs a search, and whether for news: the search it names is made before its first
reply. Small models seldom call a tool on their own, and answer news from what they learned in
training. A provider gets `news: true` for a news search and may use a mode for it.

| For | Search | Fetch |
| --- | --- | --- |
| A web page, no key | `keylessSearch()`: Wikipedia, GitHub repositories, Hacker News; for a news search, Wikipedia's In the news and Current events of the last 7 days | `directFetch()`: sites that allow cross-origin reads; Wikipedia articles and GitHub READMEs through their APIs |
| A web page, with a key | `tavilySearch({ apiKey })` or `exaSearch({ apiKey })`, with their news modes | `jinaReader()`: any page as Markdown through `r.jina.ai` (no key, about 20 pages a minute; Jina sees each URL) |
| Node | any of the above | `publicFetch({ lookup })`, with `lookup` from `node:dns/promises`: refuses hosts that resolve to private addresses, on every redirect |

### Testing

`fakeModel` from `keyhole-harness/testing` is a fake model made from behavior switches: whether it
calls tools, how it writes a call, how it thinks, where its numbers come from, which language it
answers in, whether it copies the prompt, whether its answer is cut off, and how it fills in a
skill's form. `fakeBehaviors` names the sets that reproduce the failures of small models in the live
test chats. A plan says what a careful model would call, pick on a form and answer for one question:

```ts
import { fakeBehaviors, fakeModel } from "keyhole-harness/testing";

const model = fakeModel({
  behavior: fakeBehaviors.previewReader,
  plan: { answer: (number) => `The total is ${number ?? "not known"}.` },
});
```

`model.requests` keeps a copy of every request. `test/fake-matrix.test.ts` runs every named fake
through `askWithHarness` and records the outcome of each.

### What differs from the Studio's copies

- `src/harness` is split into `src/core` (the loop, no file code) and `src/files` (the file tools
  as a plugin). `askWithHarness` runs the loop with that plugin and behaves as before.
- The adapters and the sandbox define the types they took from the app: `ConnectErrorCode`,
  `LoadErrorCode`, `CodedError`, `CustomToolSpec`.
- The WebGPU adapter imports `@mlc-ai/web-llm` directly. The Studio wrapped that import to notice a
  redeployed app; an app that wants this passes `loadRuntime: () => watch(importWebLlmRuntime)`.
- The WebGPU adapter starts its worker from the package's own `webllm-worker.js`. A Vite build
  follows that URL. Vite's dev server needs `optimizeDeps: { exclude: ["keyhole-harness"] }`, and a
  bundler that cannot follow the URL at all needs the `createWorker` option.

## Development

```bash
npm ci
npm run check   # typecheck, the core import check, tests, build
```

Needs Node 22.12 or later. `npm run check:core` fails when a file reachable from the root entry or
from `keyhole-harness/web` imports a Node built-in (the package must run in a browser), when a file in `src/core` imports
anything outside `src/core`, or when one has the word "document".

## License

MIT
