// A global setup (see vitest.config.ts): tells the tests whether this run updates snapshots (-u).
// A test cannot ask vitest that itself; the golden store (golden-store.ts) is written only then.
import type { TestProject } from "vitest/node";

declare module "vitest" {
  export interface ProvidedContext {
    /** True when vitest runs with -u (--update): file snapshots, and the golden store, are written. */
    updateSnapshots: boolean;
  }
}

export default function setup(project: TestProject): void {
  project.provide("updateSnapshots", project.config.snapshotOptions.updateSnapshot === "all");
}
