// SPDX-License-Identifier: MIT
// Vitest configuration for the Decky UI behaviour tests in tests/ui/.
// It is independent of rollup.config.mjs (the plugin bundle) and of tsconfig.json
// (npm run typecheck only covers src/).
import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

const double = (file: string) => fileURLToPath(new URL(`./tests/ui/doubles/${file}`, import.meta.url));

export default defineConfig({
  resolve: {
    // The loader provides these modules at runtime; tests use recording doubles instead.
    alias: [
      { find: /^@decky\/api$/, replacement: double("decky-api.ts") },
      { find: /^@decky\/ui$/, replacement: double("decky-ui.tsx") },
    ],
  },
  test: {
    environment: "jsdom",
    include: ["tests/ui/**/*.test.{ts,tsx}"],
    setupFiles: ["tests/ui/setup.ts"],
  },
});
