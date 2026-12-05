# keyhole-harness

Runs a chat question through a model with tools, and keeps every request inside the model's
context window, however small. For the browser and Node.

Content that fits goes into the prompt whole. Content that does not fit becomes a short card (name,
size, outline), and the model reaches the rest with exact tools: search, read a line range,
aggregate a table.

**Status: not released.** This is the repository skeleton. The code arrives in the next step.

## Development

```bash
npm ci
npm run check   # typecheck, the core import check, tests, build
```

Needs Node 22.12 or later.

## License

MIT
