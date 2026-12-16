# Limits and known issues

What keyhole-harness cannot do, and bugs that are known but not fixed. As of 2026-12-15.
Numbers come from runs in the TinyHarness Studio unless a line says otherwise.

## Known issues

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

### Thinking and output room

- Every request asks for an output room: the window, minus the request, minus a margin. The tool
  list counts in every request's size, as the adapter writes it.
- The thinking budget (`thinkingShare`) and the answer step apply only with an adapter that switches
  thinking off: WebLLM, for the models it sends `enable_thinking` to (the Qwen 3, Qwen 3.5 and
  SmolLM3 builds). With the OpenAI-compatible adapter only thinking that loops is stopped: a model
  can think until its output room is spent, and give no answer.

### OpenAI-compatible servers

- The adapter sends `max_tokens` on every request of the loop. When a server refuses the value
  (HTTP 400 or 422 naming the field, or saying the prompt and output are over the window: "… in the
  completion"), the adapter sends that request again without `max_tokens`. Once such a retry
  succeeds, it leaves `max_tokens` out of later requests whose value is that large or larger;
  smaller caps, such as `generateText`'s, still go out. If the retry fails, its error is thrown and
  nothing is learned. Each refusal costs one request. Set the adapter's `outputTokens` to the
  model's output limit to avoid the refusals.
- A refusal for a prompt and output over the window is learned like any other, though the value was
  too large only for that prompt: later requests of the same adapter that ask for as much go without
  `max_tokens`, and the server's default applies to them.

### In-browser models (WebLLM)

- Every preset runs with a 4,096-token context. Large files become a short card the model searches
  with tools, and older tool results are replaced by stand-ins.
- Numbers cost about one token per digit, so a table of numbers is large for its size: a 7.8 KB
  portfolio CSV is about 6,700 tokens. Tool results are capped in characters, so in a 4,096-token
  window such a table's overview (about 1,600 tokens) leaves the answer little more than its 512
  tokens, and in a longer chat it arrives cut short: the start of its column list.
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
