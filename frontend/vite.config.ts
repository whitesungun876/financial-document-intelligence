import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { proxy: { "/api": process.env.API_URL ?? "http://127.0.0.1:8000" } },
  build: { chunkSizeWarningLimit: 800 },
  test: { environment: "jsdom", setupFiles: "src/test/setup.ts", restoreMocks: true },
});
