# Limits and known issues

What keyhole-harness cannot do, and bugs that are known but not fixed. As of 2026-12-09 (`a208fea`).
Numbers come from runs in the TinyHarness Studio unless a line says otherwise.

## Known issues

**File reads can be lost to masking in a 4,096-token context (open).** To fit the request,
`sendWithRecovery` in `src/core/harness.ts` lowers `keepFullRounds`, so even the newest
`read_document` result can become a stand-in. When the model reads the same lines again, the files
plugin's `alreadyShown` answers "same as tool turn N" instead of resending the text. Seen with Qwen
3.5 4B on `prod-outage.log`: it found and read the right line, then answered from the file card's
placeholder text (`replication_lag_ms=<n>`) and missed the root cause.

**The OpenAI-compatible adapter does not turn thinking off in `generateText`.** The web plugin's
search decision allows 48 output tokens. A thinking model behind Ollama, LM Studio or another
server can spend them thinking, and then no search is made first. The WebLLM adapter sends
`enable_thinking: false` for this call; the OpenAI adapter does not.

**Tool calls in other formats are not run.** The parser reads `<tool_call>{...}</tool_call>`,
fenced JSON and bare JSON objects. MiniCPM5 writes `<function name="..."><param name="...">`, and
LFM2.5 writes Python-style calls: their calls are shown as the answer instead of running.

**Only `<think>` reasoning is split out.** Models that think inside `[THINK]...[/THINK]` (Ministral
3 Reasoning) show their reasoning as answer text.

## Limits

### In-browser models (WebLLM)

- Every preset runs with a 4,096-token context. Large files become a short card the model searches
  with tools, and older tool results are replaced by stand-ins.
- `q4f16` builds need the WebGPU `shader-f16` feature. Without it the preset's FP32 build is loaded,
  where one exists, and needs more GPU memory.
- Weights are kept in the browser's Cache Storage, per site. The quota depends on the browser:
  6 GB in the Claude desktop app's browser pane, 10.7 GB in Chrome on the test machine.
- The Claude desktop app's browser pane cannot store one file of about 300 MB ("Unexpected internal
  error" on `Cache.add`). Qwen 3.5 4B's first weight file is 303 MB: it loads in Chrome, not in
  that pane.
- Small models seldom call a tool on their own and answer news from their training. That is why
  the system text gives the date and the model is asked first whether to search.
- That first question also leads to searches that were not needed: 14 of 38 messages on Gemma 2 2B,
  18 of 38 on Qwen 3.5 0.8B, 0 of 38 on Qwen 3.5 2B (2026-12-06).
- Hebrew is weak on every in-browser model. Of the models tried, only the Qwen 3.5 models answered in
  readable Hebrew, and their facts can still be wrong.
- With thinking on, a small Qwen 3.5 model can think for minutes. Qwen 3.5 0.8B once thought for
  ten minutes and gave no answer.

### Web access

- `keylessSearch()` reads only Wikipedia, GitHub and Hacker News. A news search reads Wikipedia's
  In the news and Current events for the last 7 days.
- `directFetch()` reads only sites that allow cross-origin reads; many refuse.
- In Node, Wikimedia answered HTTP 429 to the default `node` user agent on its `rest.php` article
  search (2026-12-06). Browsers are not affected.
- `jinaReader()`: Jina sees every URL, allows about 20 pages a minute, and its terms say the
  service is "intended for professional use only".
- While web access is on, every question costs one extra short request (the search decision).

### Package

- Not on npm yet (`0.1.0-alpha.0`). The Studio takes it as a git dependency pinned to a commit.
- It stays on 0.x until two consumers run on it.

## Models tried and not added (2026-12-09)

Same three chats each on an RTX 3060 Ti (Qwen 3.5 4B in Chrome, the others in the Claude desktop
app's browser pane), Studio defaults, free web sources: the outage question on the sample log,
"What's the latest news?", and a short question in Hebrew.

| Model | Outage file | News | Hebrew |
| --- | --- | --- | --- |
| Qwen 3.5 4B (added) | Found the FATAL line with 5 file-tool calls; lost its text to masking | All items from the search | Readable, wrong reason |
| LFM2.5 1.2B | Needless news search; made up the line's content | All items from the search | Gibberish |
| MiniCPM5 2B | Calls in its own format, not run | Search call in its own format, not run | Broken Hebrew |
| Ministral 3 3B | Needless web search; made-up lines | Garbled dates and facts | Wrong, then looped |

Not in a WebLLM release yet (open pull requests in `mlc-ai/web-llm`): Qwen 3.6 and 3.8, LFM3.
