/**
 * Dedicated Web Worker entrypoint for @mlc-ai/web-llm.
 * Keeps all WebGPU shader compilation and token generation off the browser main thread.
 */
import { WebWorkerMLCEngineHandler } from "@mlc-ai/web-llm";

const handler = new WebWorkerMLCEngineHandler();

self.onmessage = (msg: MessageEvent) => {
  handler.onmessage(msg);
};
