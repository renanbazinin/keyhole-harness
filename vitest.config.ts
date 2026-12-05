import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    environment: "node",
    include: ["test/**/*.test.ts"],
    // The same limits as the Studio the tests come from: 15 s on CI's slower runners, 5 s locally.
    testTimeout: process.env.CI ? 15_000 : 5_000,
  },
});
