import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Bridge target for the same-origin dev proxy (contract default port 8765;
// override when that port is taken on the dev machine).
const bridgeTarget = process.env.VITE_BRIDGE_PROXY_TARGET ?? "http://127.0.0.1:8765";

export default defineConfig({
  // Relative assets so the Tauri custom-protocol shell (tauri://localhost)
  // loads the bundled dist; spike frontend proved the default also works.
  base: "./",
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    host: "127.0.0.1",
    // The stdlib dev bridge sends no CORS headers; proxy same-origin in dev.
    proxy: {
      "/__bridge": { target: bridgeTarget, changeOrigin: true, rewrite: (p) => p.replace(/^\/__bridge/, "") },
    },
  },
  preview: {
    port: 4173,
    host: "127.0.0.1",
    proxy: {
      "/__bridge": { target: bridgeTarget, changeOrigin: true, rewrite: (p) => p.replace(/^\/__bridge/, "") },
    },
  },
});
