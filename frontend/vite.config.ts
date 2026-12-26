import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { randomBytes } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

// The backend refuses calls without its token (backend/app/main.py); the proxy adds it, so the page never sees it.
function workbenchToken(): string {
  if (process.env.WB_TOKEN) return process.env.WB_TOKEN;
  const dir = process.env.WB_WORKSPACE || fileURLToPath(new URL("../workspace", import.meta.url));
  const file = join(dir, ".token");
  if (!existsSync(file)) {
    mkdirSync(dir, { recursive: true });
    writeFileSync(file, randomBytes(18).toString("base64url"));
  }
  return readFileSync(file, "utf8").trim();
}
const headers = { "X-Workbench-Token": workbenchToken() };

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        headers,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
      "/ws": {
        target: "ws://127.0.0.1:8000",
        ws: true,
        headers,
      },
    },
  },
});
