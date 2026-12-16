import commonjs from "@rollup/plugin-commonjs";
import json from "@rollup/plugin-json";
import resolve from "@rollup/plugin-node-resolve";
import typescript from "@rollup/plugin-typescript";
import { readFileSync } from "node:fs";

// @decky/api imports the plugin manifest from the virtual module "@decky/manifest"
// (the official @decky/rollup helper provides it). Resolve it to plugin.json.
const deckyManifest = {
  name: "decky-manifest",
  resolveId(id) {
    return id === "@decky/manifest" ? "\0decky-manifest" : null;
  },
  load(id) {
    return id === "\0decky-manifest"
      ? `export default ${readFileSync(new URL("./plugin.json", import.meta.url), "utf8")};`
      : null;
  },
};

export default {
  input: "src/index.tsx",
  output: {
    file: "dist/index.js",
    format: "iife",
    exports: "default",
    // @decky/api is bundled (it talks to the loader through its own internal hook);
    // only React and @decky/ui are provided by the Steam client as globals.
    globals: {
      react: "SP_REACT",
      "react-dom": "SP_REACTDOM",
      "@decky/ui": "DFL",
    },
  },
  external: ["react", "react-dom", "@decky/ui"],
  plugins: [deckyManifest, resolve(), commonjs(), json(), typescript()],
};
