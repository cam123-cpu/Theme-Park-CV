/// <reference types="vitest/config" />
import type { Socket } from "node:net";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

const BACKEND = process.env.CTD_BACKEND ?? "http://localhost:8000";

// Started with --host, Vite also answers other computers in the network. The app behind it cannot refuse those: it only
// sees the address that the browser says it used, and another computer can make that up. So this ends the connection.
const refuseOthers = (server: { httpServer: { on(what: "connection", then: (c: Socket) => void): unknown } | null }) => {
  server.httpServer?.on("connection", (c) => {
    if (!/^(::1$|127\.|::ffff:127\.)/.test(c.remoteAddress ?? "")) c.destroy();
  });
};
const onlyThisComputer: Plugin = {
  name: "only-this-computer",
  configureServer: refuseOthers,
  configurePreviewServer: refuseOthers,
};

export default defineConfig({
  plugins: [react(), onlyThisComputer],
  base: "./",
  server: {
    port: 5173,
    strictPort: true,
    // No changeOrigin: the app must see the address that the browser used. It refuses the ones it does not know, so a
    // web page of somebody else cannot use the demo through this server.
    proxy: {
      "/api": { target: BACKEND },
      "/ws": { target: BACKEND, ws: true },
    },
  },
  build: { outDir: "dist", sourcemap: true },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
    include: ["src/**/*.test.{ts,tsx}"],
    css: false,
  },
});
