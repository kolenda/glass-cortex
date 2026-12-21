import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [
    react(),
    {
      name: "distribution-licenses",
      apply: "build",
      generateBundle() {
        for (const name of ["LICENSE", "THIRD_PARTY_NOTICES.md"]) {
          this.emitFile({ type: "asset", fileName: name, source: readFileSync(resolve(import.meta.dirname, "..", name)) });
        }
      },
    },
  ],
  publicDir: "../public",
  base: "./",
  server: { port: 5173, host: "127.0.0.1" },
  worker: { format: "es" },
});
