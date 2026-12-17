# Limits and known issues

What keyhole-harness cannot do, and bugs that are known but not fixed. As of 2026-12-16.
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
- A request's size is an estimate. On all the English text, code and data of
  `test/token-counts.test.ts` together it is about right for the Gemma 2 and Gemma 3 tokenizers and
  5–8% over for Qwen 3.5's and Qwen 2.5's; text by text it is within 12% under and 25% over the
  count. Text dense in names and numbers counts low: a web page of made-up towns is 3–6% under on
  all four, and a JSON tool result 7% under on Gemma 2. Other languages are further off: German is
  24% under on Qwen 2.5, Russian up to 78% over. Llama 3's tokenizer (Llama 3.2, Hermes 3) and Gemma
  4's are not measured. The chat format's markers are counted (5 tokens a message, 4 a request), and
  a tool round as the adapter writes it (`toolCallText`, `toolResultText`), but not the
  instructions a server's chat template puts around a tool list it writes itself.
- The loop learns a scale for its estimates from each reply's count of its request. To keep it
  across questions, pass the last result's `tokenScale` to the next question with the same model
  (`tokenScale` in `HarnessConfig` or in `askWithHarness`'s options). The scale is one number for
  the whole request, so a request unlike the ones before it can still be 5–8% under its count, or
  more in another language. The WebLLM adapter reports each request's whole count, also when WebLLM
  read only its new part; an OpenAI-compatible server is taken to report the whole prompt too.
- The pre-send guard keeps room for a count up to 8% over the estimate: in a 4,096-token window it
  lets a request through up to 3,318 estimated tokens, which leaves the answer its 512 even then.
  The output room each request asks for keeps a smaller margin (2% of the window, 82 tokens in
  4,096), so a request whose estimate is further under asks for more than the window has left.
  WebLLM then stops the answer at its window (finish "length"); a server that refuses the request
  costs one request more (see below). Only a prompt that is itself over the window is a context
  overflow: the loop then masks older tool rounds and cuts tool results, and a request with no tool
  round to cut is sent again as it was.
- The thinking budget (`thinkingShare`) and the answer step apply only with an adapter that switches
  thinking off: WebLLM, for the models it sends `enable_thinking` to (the Qwen 3, Qwen 3.5 and
  SmolLM3 builds). With the OpenAI-compatible adapter only thinking that loops is stopped: a model
  can think until its output room is spent, and give no answer.

### Table skills

- A question about a file that is a table costs one or two short requests more before the loop: the
  table skill's form (thinking off, no tools; 160 output tokens with an adapter that switches
  thinking off, else up to 600). `skills: false` in `askWithHarness`'s options turns them off.
- With an adapter that does not switch thinking off, a model can spend the form's output room
  thinking: the form is given up, and the question runs as without it.
- The form lists at most 5 tables, and a column's values only when its profile has them all (at
  most 50, in 2,000 characters). An answer that names a value of another column is still looked up
  in the rows.
- A reply's answer is read as written first. One that is no choice as written is read by the choices
  it names. Separators at its ends are left out: "count :" is count, and "none;" is none even where
  the table has the value None; an answer of separators only, such as "?", is read as written. Its
  parts, between ":", ";", "|", ", " or a spaced dash, are read the longest run of them first, so a
  value or a column with a separator in it is read whole ("9:15: none" is 9:15), and "count: none" is
  count. A value on the operation, column or group line is a filter when the form lists it in one
  column only and the question names it. A filter answer of 3 characters or more that only one value
  holds as whole words is that value, when the question names that value: "9012" is "Card ending
  9012". A line that holds the lines of several fields ("operation: count; column: 2") is read as a
  line for each, split only before the name of a field that is not a column's name too: with a column
  "group", "filters: status: Open; group: B" is two filters. A form line copied with separators at
  its end is no answer, as an exact copy is. An answer whose parts name two choices, or a part that
  names nothing, is still refused and asked again. Among the parts of an answer that is no list of
  values, a number is a value only after its column or as part of one value, and a column (by name,
  letter or place) counts only when a value of that column follows it ("4: UMBRELLA INC"), and by its
  place not before a number of that column ("9: 15" may be a time). A filter answer that is only a
  column is refused: it is a column, not a value.
- The one built-in skill, table-number, makes one aggregate_table call: a sum, count, average,
  minimum or maximum, with up to 3 "=" filters and one column to group by. Several values of one
  column group by it. A count of a column counts its rows with a value there. A last row that starts
  with a total word ("Total", "סה"כ") and adds up a column of the rows above is left out. Other table
  questions (a range, a ratio, a negation, two tables at once) are left to the model's own calls.
- Skills are asked in order until one runs. Each table skill an app adds (`[...BUILTIN_SKILLS,
  mine]`) can cost one or two more form requests on every question about a table, a greeting
  included.
- The skill's call is a first call (`QuestionHooks.firstCalls`). The first calls of all plugins run
  together in turn 1, in plugin order, and `callsPerTurn` does not hold them. An app that makes
  first calls of its own and sizes their round should count the skill's result too, or pass
  `skills: false`.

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
