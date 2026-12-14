import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { Dashboard } from "./App";
import { HttpApi, type Api } from "./lib/api";
import { AppProvider } from "./lib/AppContext";
import { MockBackend } from "./fixtures/mockBackend";
import { FIXTURES, type FixtureId } from "./fixtures/snapshots";
import "./styles.css";

const params = new URLSearchParams(window.location.search);
let api: Api;
if (params.get("mock") === "1" || import.meta.env.VITE_DEMO_MOCK === "1") {
  // Fixture from ?fixture=hold_phone or a plain hash link such as #hold-lapbar.
  const f = params.get("fixture") ?? (window.location.hash.slice(1).replace(/-/g, "_") || null);
  api = new MockBackend(f && f in FIXTURES ? (f as FixtureId) : "hold_phone");
} else {
  api = new HttpApi("");
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <AppProvider api={api}>
      <Dashboard />
    </AppProvider>
  </StrictMode>,
);
