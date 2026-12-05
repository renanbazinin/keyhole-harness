import { EventMessageError } from "../core/errors.js";

/** An error whose full message is for the model (e.g. table column names), while UI logs use `eventMessage`. */
export class DocumentTextError extends EventMessageError {
  constructor(message: string, eventMessage: string) {
    super(message, eventMessage);
    this.name = "DocumentTextError";
  }
}
