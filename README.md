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
| `keyhole-harness/testing` | A scripted fake model | New |
| `keyhole-harness/large-files` | Node bridge to `llm-large-files` | Empty |
| `keyhole-harness/web` | `web_search` and `web_fetch` | Empty |
| `keyhole-harness/memory` | Notes with `remember` and `recall` | Empty |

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

Needs Node 22.12 or later. `npm run check:core` fails when a file reachable from the root entry
imports a Node built-in (the package must run in a browser), when a file in `src/core` imports
anything outside `src/core`, or when one has the word "document".

## License

MIT
