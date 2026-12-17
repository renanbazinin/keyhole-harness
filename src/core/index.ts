// The core: the loop (createHarness), its plugin contract, and the model, message and tool types.
// It imports nothing outside src/core and nothing from Node (npm run check:core).
export * from "./types.js";
export { createHarness, answerRoomFor, requestTokensFor } from "./harness.js";
export {
  askForm,
  formFits,
  formOutputTokens,
  formText,
  readFormReply,
  FORM_SYSTEM,
  type Form,
  type FormAnswers,
  type FormCheck,
  type FormField,
  type FormMiss,
  type FormQuestion,
  type FormResult,
  type FormSkip,
} from "./forms.js";
export { detectLanguageDirective } from "./language.js";
export { estimateTokens, utf8Bytes, jsonBytes, textSizes } from "./tokens.js";
export {
  ModelRequestError,
  classifyModelError,
  modelErrorOf,
  EventMessageError,
  safeErrorMessage,
  withRetry,
  until,
} from "./errors.js";
export {
  parseToolCallsFromText,
  repairJson,
  type ParsedToolCallsResult,
} from "./tool-parser.js";
export {
  createThinkStreamFilter,
  extractThinkingAndText,
  stripThinkTags,
  type ThinkStreamFilter,
  type ThinkStreamFilterOptions,
} from "./thinking.js";
export { detectRepetition, trimRepeatedTail } from "./repetition.js";
export {
  MAX_LINE_CHARACTERS,
  MAX_LINE_SPLITS,
  normalizeText,
  removeInvisible,
  foldCase,
  composed,
  sliceWhole,
  wellFormed,
  wellFormedJson,
  wrapLongLines,
  splitLines,
  numberLines,
  LineIndex,
  plural,
  stepLine,
} from "./text-utils.js";
