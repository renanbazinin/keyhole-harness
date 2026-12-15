import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    environment: "node",
    include: ["test/**/*.test.ts"],
    // Tells the tests whether this run updates snapshots (-u): the golden store is written only then.
    globalSetup: ["test/helpers/update-mode.ts"],
    // The same limits as the Studio the tests come from: 15 s on CI's slower runners, 5 s locally.
    testTimeout: process.env.CI ? 15_000 : 5_000,
  },
});
